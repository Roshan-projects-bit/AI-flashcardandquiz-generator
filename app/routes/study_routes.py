"""
routes/study_routes.py
-------------------------
Flashcards:
  POST /document/<id>/flashcards/generate   run the pipeline, save cards
  GET  /document/<id>/flashcards            review page (flip cards)
  GET  /document/<id>/flashcards/export     download as PowerPoint (.pptx)
  POST /flashcards/<id>/delete              delete one card
  POST /document/<id>/flashcards/delete_all delete every card of a document
"""

from flask import Blueprint, render_template, redirect, url_for, flash, request, send_file
from flask_login import login_required

from app.extensions import db
from app.models import Document, Flashcard
from app.generation.flashcard_generator import generate_flashcards
from app.exporters.pptx_exporter import flashcards_to_pptx
from app.config import Config
from app.auth_utils import owned_document_or_404, owned_flashcard_or_404

study_bp = Blueprint("study", __name__)


@study_bp.before_request
@login_required
def _require_login():
    """Every route in this blueprint needs a logged-in user."""
    return None

PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


@study_bp.route("/document/<int:document_id>/flashcards/generate", methods=["POST"])
def generate_flashcards_route(document_id):
    document = owned_document_or_404(document_id)
    count = max(1, min(int(request.form.get("count", Config.ITEMS_PER_GENERATION)), 30))

    existing = [f.question for f in document.flashcards]
    cards, info = generate_flashcards(document.chunks, num_cards=count, existing_questions=existing)

    if not cards:
        flash("No new, good-quality flashcards could be generated. "
              "Delete existing cards to allow similar ones, or try a longer document.", "warning")
        return redirect(url_for("upload.document_detail", document_id=document.id))

    for card in cards:
        db.session.add(Flashcard(document_id=document.id, question=card["question"],
                                 answer=card["answer"], source_chunk_text=card["source_chunk_text"]))
    db.session.commit()

    s = info["stats"]
    flash(f"Generated {len(cards)} flashcards ({s['definitions']} definitions, "
          f"{s['verified']} model questions passed the quality check).", "success")
    return redirect(url_for("study.view_flashcards", document_id=document.id))


@study_bp.route("/document/<int:document_id>/flashcards")
def view_flashcards(document_id):
    document = owned_document_or_404(document_id)
    flashcards = Flashcard.query.filter_by(document_id=document_id).order_by(Flashcard.id.asc()).all()
    return render_template("flashcards.html", document=document, flashcards=flashcards)


@study_bp.route("/document/<int:document_id>/flashcards/export")
def export_flashcards(document_id):
    document = owned_document_or_404(document_id)
    flashcards = Flashcard.query.filter_by(document_id=document_id).order_by(Flashcard.id.asc()).all()
    if not flashcards:
        flash("There are no flashcards to export yet.", "warning")
        return redirect(url_for("upload.document_detail", document_id=document_id))
    buffer = flashcards_to_pptx(document.original_filename, flashcards)
    name = document.original_filename.rsplit(".", 1)[0] + "_flashcards.pptx"
    return send_file(buffer, as_attachment=True, download_name=name, mimetype=PPTX_MIME)


@study_bp.route("/flashcards/<int:flashcard_id>/delete", methods=["POST"])
def delete_flashcard(flashcard_id):
    flashcard = owned_flashcard_or_404(flashcard_id)
    document_id = flashcard.document_id
    db.session.delete(flashcard)
    db.session.commit()
    flash("Flashcard deleted.", "info")
    return redirect(url_for("study.view_flashcards", document_id=document_id))


@study_bp.route("/document/<int:document_id>/flashcards/delete_all", methods=["POST"])
def delete_all_flashcards(document_id):
    owned_document_or_404(document_id)
    Flashcard.query.filter_by(document_id=document_id).delete()
    db.session.commit()
    flash("All flashcards for this document were deleted.", "info")
    return redirect(url_for("study.view_flashcards", document_id=document_id))
