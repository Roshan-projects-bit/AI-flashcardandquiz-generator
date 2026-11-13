"""
models/chunk.py
----------------
A Chunk is one piece of a document's text (~150 words) plus its
sentence-embedding vector. Storing the embedding as a JSON list of
floats in a TEXT column keeps everything in plain SQLite — no extra
vector database needed, which is fine at college-project scale
(a few hundred / few thousand chunks).
"""

import json
from app.extensions import db


class Chunk(db.Model):
    __tablename__ = "chunks"

    id = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(db.Integer, db.ForeignKey("documents.id"), nullable=False)
    chunk_index = db.Column(db.Integer, nullable=False)   # order within the document
    text = db.Column(db.Text, nullable=False)
    embedding_json = db.Column(db.Text, nullable=False)   # JSON-encoded float list

    def set_embedding(self, vector):
        """vector: list[float] or numpy array -> stored as JSON text."""
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        self.embedding_json = json.dumps(vector)

    def get_embedding(self):
        """Returns the embedding as a Python list[float]."""
        return json.loads(self.embedding_json)
