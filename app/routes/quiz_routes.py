"""
routes/quiz_routes.py
------------------------
  POST /document/<id>/quiz/generate  build a quiz (MCQ and/or True/False)
  GET  /quiz/<id>/take               quiz form
  POST /quiz/<id>/submit             grade, store a QuizAttempt
  GET  /quiz/<id>/history            past attempts
  GET  /quiz/<id>/export             download as PowerPoint (.pptx)
  POST /quiz/<id>/delete             delete quiz
"""

from flask import Blueprint, render_template, redirect, url_for, flash, request, send_file
from flask_login import login_required

from app.extensions import db
from app.models import Document, Quiz, QuizQuestion, QuizAttempt
from app.generation.quiz_generator import generate_quiz_questions, SUPPORTED_TYPES
from app.exporters.pptx_exporter import quiz_to_pptx
from app.auth_utils import owned_document_or_404, owned_quiz_or_404

quiz_bp = Blueprint("quiz", __name__)


@quiz_bp.before_request
@login_required
def _require_login():
    """Every route in this blueprint needs a logged-in user."""
    return None

PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


@quiz_bp.route("/document/<int:document_id>/quiz/generate", methods=["POST"])
def generate_quiz_route(document_id):
    document = owned_document_or_404(document_id)

    types_selected = [t for t in request.form.getlist("types") if t in SUPPORTED_TYPES] or list(SUPPORTED_TYPES)
    per_type = max(1, min(int(request.form.get("per_type", 4)), 15))

    all_questions, info = generate_quiz_questions(document.chunks, types_selected, per_type=per_type)

    if not all_questions:
        flash("Could not generate a good quiz from this document. Try a longer document.", "warning")
        return redirect(url_for("upload.document_detail", document_id=document.id))

    quiz = Quiz(document_id=document.id, title=f"Quiz - {document.original_filename}")
    db.session.add(quiz)
    db.session.flush()

    for q in all_questions:
        question = QuizQuestion(quiz_id=quiz.id, question_type=q["type"],
                                question_text=q["question"], correct_answer=q["correct_answer"])
        if q["choices"]:
            question.set_choices(q["choices"])
        db.session.add(question)
    db.session.commit()

    flash(f"Generated a quiz with {len(all_questions)} questions.", "success")
    return redirect(url_for("quiz.take_quiz", quiz_id=quiz.id))


@quiz_bp.route("/quiz/<int:quiz_id>/take")
def take_quiz(quiz_id):
    quiz = owned_quiz_or_404(quiz_id)
    return render_template("quiz.html", quiz=quiz)


@quiz_bp.route("/quiz/<int:quiz_id>/submit", methods=["POST"])
def submit_quiz(quiz_id):
    quiz = owned_quiz_or_404(quiz_id)
    questions = quiz.active_questions

    score, results = 0, []
    for question in questions:
        submitted = request.form.get(f"question_{question.id}", "").strip()
        is_correct = submitted.lower() == question.correct_answer.strip().lower()
        score += is_correct
        results.append({"question": question.question_text, "submitted": submitted,
                        "correct_answer": question.correct_answer, "is_correct": is_correct})

    db.session.add(QuizAttempt(quiz_id=quiz.id, score=score, total_questions=len(questions)))
    db.session.commit()
    return render_template("quiz_result.html", quiz=quiz, results=results, score=score, total=len(questions))


@quiz_bp.route("/quiz/<int:quiz_id>/history")
def quiz_history(quiz_id):
    quiz = owned_quiz_or_404(quiz_id)
    attempts = QuizAttempt.query.filter_by(quiz_id=quiz_id).order_by(QuizAttempt.taken_at.desc()).all()
    return render_template("quiz_history.html", quiz=quiz, attempts=attempts)


@quiz_bp.route("/quiz/<int:quiz_id>/export")
def export_quiz(quiz_id):
    quiz = owned_quiz_or_404(quiz_id)
    buffer = quiz_to_pptx(quiz.title, quiz.active_questions)
    return send_file(buffer, as_attachment=True, download_name="quiz.pptx", mimetype=PPTX_MIME)


@quiz_bp.route("/quiz/<int:quiz_id>/delete", methods=["POST"])
def delete_quiz(quiz_id):
    quiz = owned_quiz_or_404(quiz_id)
    document_id = quiz.document_id
    db.session.delete(quiz)
    db.session.commit()
    flash("Quiz deleted.", "info")
    return redirect(url_for("upload.document_detail", document_id=document_id))
