"""
auth_utils.py
--------------
Ownership helpers. Every document/flashcard/quiz belongs to one user; these
fetch a record only if it belongs to the logged-in user and otherwise return
404 (rather than 403) so other people's record ids can't even be probed.
"""

from flask import abort
from flask_login import current_user

from app.models import Document, Flashcard, Quiz


def owned_document_or_404(document_id):
    document = Document.query.filter_by(id=document_id, user_id=current_user.id).first()
    if document is None:
        abort(404)
    return document


def owned_flashcard_or_404(flashcard_id):
    flashcard = Flashcard.query.get_or_404(flashcard_id)
    owned_document_or_404(flashcard.document_id)
    return flashcard


def owned_quiz_or_404(quiz_id):
    quiz = Quiz.query.get_or_404(quiz_id)
    owned_document_or_404(quiz.document_id)
    return quiz
