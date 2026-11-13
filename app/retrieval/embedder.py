"""
retrieval/embedder.py
----------------------
Thin wrapper around Sentence-Transformers (all-MiniLM-L6-v2 — free,
open-source, 384-dim, runs fast on CPU). Loaded once as a module-level
singleton so we don't reload the model on every request.
"""

from sentence_transformers import SentenceTransformer
from app.config import Config

_model = None  # lazy-loaded singleton


def get_embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(Config.EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts):
    """
    texts: list[str]
    returns: numpy array of shape (len(texts), embedding_dim)
    """
    model = get_embedder()
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def embed_query(text: str):
    """Embed a single query string. Returns a 1D numpy array."""
    model = get_embedder()
    return model.encode([text], convert_to_numpy=True, show_progress_bar=False)[0]


def cosine_matrix(a, b):
    """Cosine similarity between every row of `a` and every row of `b`."""
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a @ b.T
