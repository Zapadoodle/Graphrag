"""Stage 3 (semantic pipeline): 384-D embeddings.

Uses sentence-transformers (all-MiniLM-L6-v2 by default). If it isn't installed or the model
can't be downloaded, falls back to a deterministic hashing embedder (also 384-D) so the app runs.
"""
import hashlib, os, re
import numpy as np

DIM = 384
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _split_ident(tok):
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).replace("_", " ").lower().split()
    return parts or [tok.lower()]


class HashingEmbedder:
    name = "hashing-384 (fallback)"

    def encode(self, texts):
        out = np.zeros((len(texts), DIM), dtype="float32")
        for i, t in enumerate(texts):
            for tok in _TOKEN.findall(t):
                for w in [tok.lower()] + _split_ident(tok):
                    h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                    out[i, h % DIM] += 1.0 if (h >> 20) & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class STEmbedder:
    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.name = model_name

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False), dtype="float32")


_EMB = None


def get_embedder():
    global _EMB
    if _EMB is None:
        try:
            _EMB = STEmbedder(os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
        except Exception as e:  # missing package / offline
            print(f"[embeddings] sentence-transformers unavailable ({type(e).__name__}); using hashing fallback")
            _EMB = HashingEmbedder()
    return _EMB
