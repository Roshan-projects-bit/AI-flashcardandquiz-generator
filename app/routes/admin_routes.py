"""
routes/admin_routes.py
------------------------
Read-only admin panel (only users with is_admin=True can open it):
  GET /admin              site totals + list of all users (searchable)
  GET /admin/users/<id>   one user's uploaded documents and quiz history

Everyone else gets 403 Forbidden; logged-out visitors are sent to /login.
Make someone an admin with:   flask --app run make-admin <username>
(or set ADMIN_USERNAMES=name1,name2 in the environment).
"""

from flask import Blueprint, render_template, request, abort
from flask_login import login_required, current_user
from sqlalchemy import func, or_

from app.extensions import db
from app.models import User, Document, Flashcard, Quiz, QuizAttempt

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.before_request
@login_required
def _require_admin():
    """Every route in this blueprint is admin-only."""
    if not current_user.is_admin:
        abort(403)
    return None


@admin_bp.route("/")
def dashboard():
    q = request.args.get("q", "").strip()
    query = User.query
    if q:
        like = f"%{q}%"
        query = query.filter(or_(User.username.ilike(like), User.email.ilike(like)))
    users = query.order_by(User.created_at.desc()).all()

    # per-user counts (one grouped query each instead of one query per user)
    doc_counts = dict(db.session.query(Document.user_id, func.count(Document.id))
                      .group_by(Document.user_id).all())
    attempt_stats = {
        uid: (n, avg or 0)
        for uid, n, avg in db.session.query(
            Document.user_id,
            func.count(QuizAttempt.id),
            func.avg(QuizAttempt.score * 100.0 / func.nullif(QuizAttempt.total_questions, 0)),
        )
        .join(Quiz, Quiz.document_id == Document.id)
        .join(QuizAttempt, QuizAttempt.quiz_id == Quiz.id)
        .group_by(Document.user_id).all()
    }
    rows = [{
        "user": u,
        "documents": doc_counts.get(u.id, 0),
        "attempts": attempt_stats.get(u.id, (0, 0))[0],
        "avg_pct": attempt_stats.get(u.id, (0, 0))[1],
    } for u in users]

    totals = {
        "users": User.query.count(),
        "documents": Document.query.count(),
        "flashcards": Flashcard.query.count(),
        "quizzes": Quiz.query.count(),
        "attempts": QuizAttempt.query.count(),
    }
    return render_template("admin_dashboard.html", rows=rows, totals=totals, q=q)


@admin_bp.route("/users/<int:user_id>")
def user_detail(user_id):
    user = db.session.get(User, user_id)
    if user is None:
        abort(404)

    documents = Document.query.filter_by(user_id=user.id).order_by(Document.uploaded_at.desc()).all()
    doc_ids = [d.id for d in documents]
    flash_counts = dict(db.session.query(Flashcard.document_id, func.count(Flashcard.id))
                        .filter(Flashcard.document_id.in_(doc_ids))
                        .group_by(Flashcard.document_id).all()) if doc_ids else {}
    quiz_counts = dict(db.session.query(Quiz.document_id, func.count(Quiz.id))
                       .filter(Quiz.document_id.in_(doc_ids))
                       .group_by(Quiz.document_id).all()) if doc_ids else {}

    # quiz history = every attempt on a quiz that belongs to one of this user's documents
    attempts = (
        db.session.query(QuizAttempt, Quiz, Document)
        .join(Quiz, QuizAttempt.quiz_id == Quiz.id)
        .join(Document, Quiz.document_id == Document.id)
        .filter(Document.user_id == user.id)
        .order_by(QuizAttempt.taken_at.desc())
        .all()
    )
    pcts = [a.score * 100.0 / a.total_questions for a, _, _ in attempts if a.total_questions]
    summary = {
        "attempts": len(attempts),
        "average": sum(pcts) / len(pcts) if pcts else 0,
        "best": max(pcts) if pcts else 0,
    }
    return render_template("admin_user.html", user=user, documents=documents,
                           flash_counts=flash_counts, quiz_counts=quiz_counts,
                           attempts=attempts, summary=summary)
