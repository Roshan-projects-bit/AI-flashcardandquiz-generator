"""
models/document.py
-------------------
Represents one uploaded study material (PDF/DOCX/TXT).
Each Document owns many Chunks (its text split into pieces) and,
through generation, many Flashcards and Quizzes.
"""

from datetime import datetime
from app.extensions import db


class Document(db.Model):
    __tablename__ = "documents"

    id = db.Column(db.Integer, primary_key=True)
    # Owner. Nullable only so databases created before login existed still load.
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    file_type = db.Column(db.String(10), nullable=False)      # pdf / docx / txt
    upload_path = db.Column(db.String(500), nullable=False)
    full_text_length = db.Column(db.Integer, default=0)       # char count, for display
    # SHA-256 fingerprint of the cleaned text; used to detect re-uploads of the same document
    content_hash = db.Column(db.String(64), nullable=True, index=True)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)

    # Relationships (cascade delete so removing a document cleans up everything)
    chunks = db.relationship("Chunk", backref="document", cascade="all, delete-orphan")
    flashcards = db.relationship("Flashcard", backref="document", cascade="all, delete-orphan")
    quizzes = db.relationship("Quiz", backref="document", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "original_filename": self.original_filename,
            "file_type": self.file_type,
            "uploaded_at": self.uploaded_at.strftime("%Y-%m-%d %H:%M"),
            "num_chunks": len(self.chunks),
        }
