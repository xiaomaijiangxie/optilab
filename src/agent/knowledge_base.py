"""Small local knowledge base used to ground follow-up answers.

The preferred backend is ChromaDB with a multilingual sentence-transformer.
Both dependencies are optional at runtime: when they or the model weights are
not available, retrieval falls back to a deterministic local TF-IDF index.
This keeps the web application usable offline and makes evaluation repeatable.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import threading
from typing import Any


DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_KNOWLEDGE_DIR = _PROJECT_ROOT / "knowledge"
_EN_TOKEN_RE = re.compile(r"[a-zA-Z]+(?:\d+(?:\.\d+)?)?|\d+(?:\.\d+)?")
_ZH_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


@dataclass(frozen=True)
class KnowledgeDocument:
    """One retrievable Markdown knowledge chunk."""

    doc_id: str
    title: str
    content: str
    source: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.content}".strip()


def _tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text without external dependencies."""
    lowered = text.lower()
    tokens = _EN_TOKEN_RE.findall(lowered)
    for run in _ZH_RUN_RE.findall(lowered):
        tokens.extend(run)
        tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


class KnowledgeBase:
    """Load Markdown chunks and retrieve the most relevant local knowledge."""

    def __init__(
        self,
        knowledge_dir: str | os.PathLike[str] | None = None,
        *,
        model_name: str = DEFAULT_MODEL,
        prefer_embeddings: bool = True,
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir or _DEFAULT_KNOWLEDGE_DIR)
        self.model_name = model_name
        self.documents = self._load_documents()
        self.backend = "tfidf"
        self.backend_error: str | None = None
        self._collection: Any = None
        self._tfidf_vectors: list[dict[str, float]] = []
        self._build_tfidf_index()

        if prefer_embeddings:
            self._try_build_chroma_index()

    def _load_documents(self) -> list[KnowledgeDocument]:
        if not self.knowledge_dir.is_dir():
            return []

        documents: list[KnowledgeDocument] = []
        for path in sorted(self.knowledge_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8").strip()
            if not raw:
                continue
            lines = raw.splitlines()
            title = lines[0].lstrip("# ").strip() if lines else path.stem
            content = "\n".join(lines[1:]).strip() or raw
            documents.append(
                KnowledgeDocument(
                    doc_id=path.stem,
                    title=title,
                    content=content,
                    source=path.name,
                )
            )
        return documents

    def _build_tfidf_index(self) -> None:
        counters = [Counter(_tokenize(document.text)) for document in self.documents]
        document_frequency: Counter[str] = Counter()
        for counter in counters:
            document_frequency.update(counter.keys())

        document_count = max(len(counters), 1)
        self._idf = {
            token: math.log((1 + document_count) / (1 + frequency)) + 1
            for token, frequency in document_frequency.items()
        }
        self._tfidf_vectors = [self._normalise(counter) for counter in counters]

    def _normalise(self, counter: Counter[str]) -> dict[str, float]:
        vector = {
            token: (1 + math.log(count)) * self._idf.get(token, 1.0)
            for token, count in counter.items()
            if count > 0
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm:
            return {token: value / norm for token, value in vector.items()}
        return vector

    def _try_build_chroma_index(self) -> None:
        """Build an in-memory semantic index when all local pieces exist."""
        if not self.documents:
            return
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(self.model_name, local_files_only=True)
            except TypeError:
                # Older sentence-transformers versions do not expose this flag.
                # Avoid an implicit download unless explicitly allowed.
                if os.getenv("RAG_ALLOW_MODEL_DOWNLOAD", "0") != "1":
                    raise RuntimeError("embedding model is not cached locally")
                model = SentenceTransformer(self.model_name)

            embeddings = model.encode(
                [document.text for document in self.documents],
                normalize_embeddings=True,
            ).tolist()
            client = chromadb.EphemeralClient()
            collection = client.create_collection(
                name="optilab_knowledge",
                metadata={"hnsw:space": "cosine"},
            )
            collection.add(
                ids=[document.doc_id for document in self.documents],
                documents=[document.text for document in self.documents],
                metadatas=[
                    {"source": document.source, "title": document.title}
                    for document in self.documents
                ],
                embeddings=embeddings,
            )
            self._embedding_model = model
            self._collection = collection
            self.backend = "chroma"
        except Exception as exc:  # Optional backend: deterministic fallback is expected.
            self.backend_error = f"{type(exc).__name__}: {exc}"

    def _retrieve_tfidf(self, query: str, top_k: int) -> list[dict[str, Any]]:
        query_vector = self._normalise(Counter(_tokenize(query)))
        ranked: list[tuple[float, KnowledgeDocument]] = []
        for document, vector in zip(self.documents, self._tfidf_vectors):
            score = sum(value * vector.get(token, 0.0) for token, value in query_vector.items())
            ranked.append((score, document))
        ranked.sort(key=lambda item: (-item[0], item[1].source))

        # Return a deterministic result even for an out-of-domain query. The LLM
        # is told to ignore irrelevant context; scores remain visible for audit.
        return [
            {
                "content": document.text,
                "source": document.source,
                "title": document.title,
                "score": round(score, 6),
            }
            for score, document in ranked[:top_k]
        ]

    def retrieve_with_metadata(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve chunks, including sources and comparable relevance scores."""
        query = query.strip()
        if not query or top_k <= 0 or not self.documents:
            return []
        top_k = min(top_k, len(self.documents))

        if self.backend == "chroma" and self._collection is not None:
            embedding = self._embedding_model.encode([query], normalize_embeddings=True).tolist()
            result = self._collection.query(query_embeddings=embedding, n_results=top_k)
            rows: list[dict[str, Any]] = []
            for content, metadata, distance in zip(
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            ):
                rows.append(
                    {
                        "content": content,
                        "source": metadata.get("source", ""),
                        "title": metadata.get("title", ""),
                        "score": round(max(0.0, 1.0 - float(distance)), 6),
                    }
                )
            return rows

        return self._retrieve_tfidf(query, top_k)

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """Return the content of the top matching knowledge chunks."""
        return [item["content"] for item in self.retrieve_with_metadata(query, top_k)]


_default_instance: KnowledgeBase | None = None
_instance_lock = threading.Lock()


def get_knowledge_base() -> KnowledgeBase:
    """Return the process-wide, lazily constructed knowledge base."""
    global _default_instance
    if _default_instance is None:
        with _instance_lock:
            if _default_instance is None:
                _default_instance = KnowledgeBase()
    return _default_instance


def retrieve(query: str, top_k: int = 3) -> list[str]:
    """Convenience API required by the Agent layer."""
    return get_knowledge_base().retrieve(query, top_k)

