"""
retrieval/retriever.py
-----------------------
The "R" in RAG. Given a document's stored Chunks (each with a
pre-computed embedding) and a query, returns the top-K most relevant
chunks by cosine similarity.

For a college-project scale (hundreds of chunks per document) brute-
force cosine similarity via scikit-learn is fast enough and needs no
extra vector-database dependency (FAISS etc.) — keeping the stack
simple and fully explainable in a viva/defense.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.config import Config
from app.retrieval.embedder import embed_query


def retrieve_relevant_chunks(query: str, chunks, top_k: int = Config.TOP_K_CHUNKS):
    """
    query : natural-language string describing what to generate
            (e.g. "key definitions and facts from this material")
    chunks: list of Chunk model instances belonging to one document
    top_k : how many chunks to return

    Returns: list of Chunk instances, most relevant first.
    """
    if not chunks:
        return []

    query_vec = embed_query(query).reshape(1, -1)
    chunk_vectors = np.array([c.get_embedding() for c in chunks])

    similarities = cosine_similarity(query_vec, chunk_vectors)[0]

    # Rank chunk indices by similarity, descending
    ranked_indices = np.argsort(similarities)[::-1][:top_k]

    return [chunks[i] for i in ranked_indices]


def retrieve_all_chunks_in_order(chunks):
    """
    For flashcard/quiz generation we often want broad coverage of the
    WHOLE document rather than chunks similar to one query. This helper
    just returns chunks in their original document order, used when we
    iterate chunk-by-chunk to generate one Q&A per chunk.
    """
    return sorted(chunks, key=lambda c: c.chunk_index)
