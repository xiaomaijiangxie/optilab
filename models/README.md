# PyTorch intent model

`torch_intent.pt` is produced by:

```powershell
python scripts/train_torch_intent.py
```

The model is a 2048-dimensional character n-gram hashing encoder followed by a
two-layer PyTorch MLP. It performs multi-label classification over the six
registered Agent tools and is used as the local learned fallback between the
cloud LLM and the final deterministic keyword matcher.

