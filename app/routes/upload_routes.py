"""
routes/upload_routes.py
--------------------------
Handles the document upload flow (the "Controller" for Document):
  GET  /                -> home page, list of uploaded documents
  POST /upload           -> save file, run the NLP pipeline
                             (extract -> clean -> chunk -> embed -> store)
  GET  /document/<id>    -> document detail page (flashcards/quiz actions)
  POST /document/<id>/delete -> remove a document and its generated content
"""

import hashlib
import os
import uuid
from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename

from app.extensions import db
from app.models import Document, Chunk
from app.nlp.extractor import extract_text
from app.nlp.cleaner import clean_text
from app.nlp.chunker import split_into_chunks
from app.retrieval.embedder import embed_texts
from app.config import Config
from app.auth_utils import owned_document_or_404

upload_bp = Blueprint("upload", __name__)


@upload_bp.before_request
@login_required
def _require_login():
    """Every route in this blueprint needs a logged-in user."""
    return None


def _allowed_file(filename: str) -> bool:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in Config.ALLOWED_EXTENSIONS


def _content_hash(cleaned_text: str) -> str:
    """Fingerprint of a document's text (case/whitespace-insensitive). Two uploads of
    the same file - even renamed, or re-saved so the bytes differ - get the same hash."""
    normalized = " ".join(cleaned_text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _find_duplicate(content_hash: str):
    """Return the current user's existing Document with this content, or None.
    Documents uploaded before this check existed have no hash yet; they are
    fingerprinted here (once) from their stored file, then remembered."""
    documents = Document.query.filter_by(user_id=current_user.id).order_by(Document.uploaded_at.asc()).all()
    changed = False
    for doc in documents:
        if doc.content_hash is None:
            try:
                doc.content_hash = _content_hash(clean_text(extract_text(doc.upload_path, doc.file_type)))
            except Exception:
                doc.content_hash = ""          # file missing/unreadable: never matches, never retried
            changed = True
        if doc.content_hash == content_hash:
            if changed:
                db.session.commit()
            return doc
    if changed:
        db.session.commit()
    return None


@upload_bp.route("/")
def index():
    documents = Document.query.filter_by(user_id=current_user.id).order_by(Document.uploaded_at.desc()).all()
    return render_template("index.html", documents=documents)


@upload_bp.route("/upload", methods=["POST"])
def upload_document():
    file = request.files.get("document")

    if not file or file.filename == "":
        flash("Please choose a file to upload.", "warning")
        return redirect(url_for("upload.index"))

    if not _allowed_file(file.filename):
        flash("Unsupported file type. Please upload a PDF, DOCX, PPTX, or TXT file.", "danger")
        return redirect(url_for("upload.index"))

    # Save with a unique name to avoid collisions, keep the original for display
    original_filename = secure_filename(file.filename)
    file_type = original_filename.rsplit(".", 1)[-1].lower()
    stored_filename = f"{uuid.uuid4().hex}_{original_filename}"
    save_path = os.path.join(current_app.config["UPLOAD_FOLDER"], stored_filename)
    file.save(save_path)

    # --- NLP pipeline: extract -> clean -> chunk -> embed ---
    raw_text = extract_text(save_path, file_type)
    cleaned = clean_text(raw_text)

    if len(cleaned) < 50:
        flash("Could not extract meaningful text from this file. Try another file.", "danger")
        os.remove(save_path)
        return redirect(url_for("upload.index"))

    # --- Duplicate check (before the slow embedding step) ---
    content_hash = _content_hash(cleaned)
    existing = _find_duplicate(content_hash)
    if existing:
        os.remove(save_path)
        when = current_app.jinja_env.filters["localtime"](existing.uploaded_at)
        flash(f"This document already exists in your library as '{existing.original_filename}' "
              f"(uploaded {when}). It was not uploaded again.", "warning")
        return redirect(url_for("upload.document_detail", document_id=existing.id))

    chunk_texts = split_into_chunks(cleaned)
    if not chunk_texts:
        flash("Document was too short to process.", "danger")
        os.remove(save_path)
        return redirect(url_for("upload.index"))

    embeddings = embed_texts(chunk_texts)

    # --- Persist to SQLite ---
    document = Document(
        user_id=current_user.id,
        filename=stored_filename,
        original_filename=original_filename,
        file_type=file_type,
        upload_path=save_path,
        full_text_length=len(cleaned),
        content_hash=content_hash,
    )
    db.session.add(document)
    db.session.flush()  # get document.id before creating chunks

    for i, (chunk_text, vector) in enumerate(zip(chunk_texts, embeddings)):
        chunk = Chunk(document_id=document.id, chunk_index=i, text=chunk_text)
        chunk.set_embedding(vector)
        db.session.add(chunk)

    db.session.commit()

    flash(f"'{original_filename}' uploaded and processed into {len(chunk_texts)} chunks.", "success")
    return redirect(url_for("upload.document_detail", document_id=document.id))


@upload_bp.route("/document/<int:document_id>")
def document_detail(document_id):
    document = owned_document_or_404(document_id)
    return render_template("document.html", document=document)


@upload_bp.route("/document/<int:document_id>/delete", methods=["POST"])
def delete_document(document_id):
    document = owned_document_or_404(document_id)

    # Remove the physical file too, not just the DB row
    if os.path.exists(document.upload_path):
        os.remove(document.upload_path)

    db.session.delete(document)  # cascades to chunks/flashcards/quizzes
    db.session.commit()

    flash("Document deleted.", "info")
    return redirect(url_for("upload.index"))
