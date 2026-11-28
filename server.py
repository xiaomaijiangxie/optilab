"""Phase 3 Web Server — Flask backend for OptiLab dashboard."""

from __future__ import annotations

import io
import json
import logging
import math
import os
import traceback
import uuid
import zipfile

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from src.agent.config import ask_llm, is_llm_available, is_vlm_available
from src.agent.intent import recognize_intent
from src.agent.image_type import detect_image_type
from src.agent.knowledge_base import get_knowledge_base
from src.agent.orchestrator import run_analysis
from src.agent.registry import ALL_TOOL_IDS
from src.agent.router import route
from src.agent.torch_intent import is_torch_intent_available
from src.core.image_io import read_image
from src.core.output_manager import write_json
from src.report.generator import generate_report
from src.report.quality import assess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DASHBOARD_DIR = os.path.join(BASE_DIR, "dashboard")

app = Flask(__name__, static_folder=None)
CORS(app)
from src.agent.tasks import bp as tasks_blueprint
app.register_blueprint(tasks_blueprint)
from src.agent.learning import bp as learning_blueprint
app.register_blueprint(learning_blueprint)
# 500MB — 防止单次请求超过 Flask 默认上限（实际上 werkzeug 默认 None，但显式设置更稳）
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

# 让请求日志和异常都打到 stderr，IDE/终端里能直接看到
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("optilab.server")


@app.errorhandler(Exception)
def _handle_unhandled(e):
    log.error("Unhandled exception on %s %s:\n%s", request.method, request.path, traceback.format_exc())
    return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.errorhandler(413)
def _handle_too_large(e):
    return jsonify({"error": f"File too large: {request.content_length} bytes"}), 413


def _json_safe(value):
    """Convert analysis values into Flask-serializable JSON values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# ─── Static file routes ────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(DASHBOARD_DIR, "index.html")


@app.route("/<path:filename>")
def dashboard_static(filename):
    return send_from_directory(DASHBOARD_DIR, filename)


@app.route("/output/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)


# ─── API routes ────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "llm_available": is_llm_available(),
        "vlm_available": is_vlm_available(),
        "torch_intent_available": is_torch_intent_available(),
    })


@app.route("/api/analyze", methods=["POST"])
def analyze():
    log.info("POST /api/analyze content_length=%s files=%s", request.content_length, list(request.files.keys()))
    try:
        if "image" not in request.files and "images" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        session_id = uuid.uuid4().hex[:8]
        session_output = os.path.join(OUTPUT_DIR, "web", session_id)
        os.makedirs(session_output, exist_ok=True)

        prompt = request.form.get("prompt", "")
        tools_raw = request.form.get("tools", "")
        use_llm = request.form.get("use_llm", "true").lower() != "false"
        use_torch = request.form.get("use_torch", "true").lower() != "false"
        use_vlm = request.form.get("use_vlm", "true").lower() != "false"
        module_params_raw = request.form.get("module_params", "")

        module_params = {}
        if module_params_raw:
            try:
                module_params = json.loads(module_params_raw)
            except json.JSONDecodeError:
                return jsonify({"error": "Invalid module_params JSON"}), 400

        image = None
        extra_images = []

        if "image" in request.files:
            file = request.files["image"]
            filename = secure_filename(file.filename) or "image.png"
            tmp_path = os.path.join(session_output, filename)
            file.save(tmp_path)
            image = read_image(tmp_path)

        if "images" in request.files:
            for index, f in enumerate(request.files.getlist("images")):
                original_name = secure_filename(f.filename) or f"image_{index + 1}.png"
                tmp_path = os.path.join(session_output, original_name)
                f.save(tmp_path)
                extra_images.append(read_image(tmp_path))
            if image is None and extra_images:
                image = extra_images[0]

        if image is None:
            return jsonify({"error": "Could not load image"}), 400

        # Determine tools
        if tools_raw:
            tools = [t.strip() for t in tools_raw.split(",") if t.strip()]
            unknown = [t for t in tools if t not in ALL_TOOL_IDS]
            if unknown:
                return jsonify({"error": f"Unknown tools: {unknown}"}), 400
            intent_result = {"intents": tools, "confidence": 1.0, "method": "explicit"}
            image_type_result = {"features": [], "confidence": 0.0, "method": "skipped"}
            route_result = {"tools": tools, "conflicts": [], "warnings": []}
        else:
            intent_result = recognize_intent(prompt, use_llm=use_llm, use_torch=use_torch)
            image_type_result = detect_image_type(image, use_vlm=use_vlm)
            route_result = route(intent_result, image_type_result)
            tools = route_result["tools"]

        # Run analysis
        analysis = run_analysis(
            image=image,
            tools=tools,
            output_dir=session_output,
            extra_images=extra_images,
            module_params=module_params,
        )

        # Convert plot paths to URL paths
        results = analysis.get("results", {})
        for tool_id, tool_result in results.items():
            tool_result["quality"] = assess(tool_id, tool_result)
            plots = tool_result.get("plots", {})
            url_plots = {}
            for name, filepath in plots.items():
                if filepath and os.path.isabs(filepath):
                    rel = os.path.relpath(filepath, OUTPUT_DIR).replace("\\", "/")
                    url_plots[name] = f"/output/{rel}"
                else:
                    url_plots[name] = filepath
            tool_result["plots"] = url_plots

        # Generate report
        report_md = ""
        try:
            report_md = generate_report(analysis, user_prompt=prompt, use_llm=use_llm)
        except Exception:
            report_md = "Report generation failed."

        payload = {
            "session_id": session_id,
            "intent": intent_result,
            "image_type": image_type_result,
            "route": route_result,
            "results": results,
            "errors": analysis.get("errors", {}),
            "report_md": report_md,
        }

        # Persist to disk for export
        write_json(os.path.join(session_output, "results.json"), payload)
        with open(os.path.join(session_output, "report.md"), "w", encoding="utf-8") as f:
            f.write(report_md)

        log.info("analyze OK session=%s tools=%s", session_id, tools)
        return jsonify(_json_safe(payload))
    except Exception as e:
        log.error("analyze FAILED: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()
    context = data.get("context", {})

    if not message:
        return jsonify({"error": "Empty message"}), 400

    rag_enabled = os.getenv("RAG_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}
    rag_items = []
    rag_backend = "disabled"
    if rag_enabled:
        try:
            top_k = max(1, min(int(os.getenv("RAG_TOP_K", "3")), 5))
        except ValueError:
            top_k = 3
        try:
            knowledge_base = get_knowledge_base()
            rag_items = knowledge_base.retrieve_with_metadata(message, top_k=top_k)
            rag_backend = knowledge_base.backend
        except Exception as exc:
            # Retrieval must not make the original chat capability unavailable.
            log.warning("RAG retrieval failed: %s", exc)
            rag_backend = "error"

    rag_info = {
        "enabled": rag_enabled,
        "backend": rag_backend,
        "sources": [
            {
                "source": item["source"],
                "title": item["title"],
                "score": item["score"],
            }
            for item in rag_items
        ],
    }

    if not is_llm_available():
        return jsonify({
            "reply": "LLM is not configured. Please set the relevant environment variables.",
            "method": "fallback",
            "rag": rag_info,
        })

    # Reassess old contexts too: older clients did not attach quality metadata.
    raw_results = context.get("results", {})
    summary = {}
    if isinstance(raw_results, dict):
        for tool_id, result in raw_results.items():
            if tool_id not in ALL_TOOL_IDS or not isinstance(result, dict):
                continue
            quality = assess(tool_id, result)
            entry = {"success": result.get("success"), "quality": quality}
            if quality["status"] != "invalid":
                entry["measurement"] = generate_report({"results": {tool_id: result}}, use_llm=False)
            summary[tool_id] = entry
    results_summary = json.dumps(summary, ensure_ascii=False, default=str)[:12000]

    retrieved_context = "\n\n".join(
        f"[{item['source']}]\n{item['content'][:1500]}" for item in rag_items
    ) or "No relevant local knowledge was retrieved."
    system_prompt = (
        "You are an image quality analysis expert assistant. "
        "Answer using the analysis results and relevant local knowledge below. "
        "If the retrieved material is irrelevant or insufficient, say so instead of inventing facts. "
        "Treat invalid results as unavailable; never use them as evidence. "
        "For limited results state their scope and reasons and do not generalize beyond that scope. "
        "Quality assessments take precedence over any report text. "
        "When using local knowledge, cite its filename in square brackets. "
        "Reply in the same language as the user's question. Be concise and practical.\n\n"
        f"Retrieved local knowledge:\n{retrieved_context}"
    )
    user_content = (
        f"Analysis results:\n{results_summary}\n\n"
        f"User question: {message}"
    )

    try:
        reply = ask_llm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.7,
            max_tokens=800,
        )
        return jsonify({"reply": reply, "method": "llm_rag" if rag_items else "llm", "rag": rag_info})
    except Exception as exc:
        return jsonify({
            "reply": f"LLM call failed: {exc}",
            "method": "fallback",
            "rag": rag_info,
        })


@app.route("/api/params-schema", methods=["GET"])
def params_schema():
    from src.agent.registry import TOOLS
    schema = {}
    for tool in TOOLS:
        schema[tool["id"]] = {
            "name": tool["name_cn"],
            "params": tool.get("params_schema", {}),
        }
    return jsonify(schema)


@app.route("/api/export/<session_id>", methods=["GET"])
def export_session(session_id):
    if not session_id.isalnum() or len(session_id) > 16:
        return jsonify({"error": "Invalid session id"}), 400

    session_dir = os.path.join(OUTPUT_DIR, "web", session_id)
    if not os.path.isdir(session_dir):
        return jsonify({"error": "Session not found"}), 404

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _dirs, files in os.walk(session_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                arcname = os.path.relpath(fpath, session_dir).replace("\\", "/")
                zf.write(fpath, arcname)
    buf.seek(0)

    from flask import send_file
    return send_file(
        buf,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"OptiLab_{session_id}.zip",
    )


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # threaded=True: 允许并发请求（避免长分析阻塞静态文件请求）
    # use_reloader=False: 禁止热重载，防止分析过程中 output/ 目录变化触发重启，导致浏览器 "Failed to fetch"
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, use_reloader=False)
