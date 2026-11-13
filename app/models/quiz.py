"""
models/quiz.py
---------------
Three related tables:

Quiz          - a generated quiz belonging to a document (a "session" of questions)
QuizQuestion  - one question inside a quiz. question_type is one of:
                'mcq', 'true_false'   (fill-in-the-blank was removed; old
                'fill_blank' rows may still exist in older databases and are hidden)
                For MCQ, choices_json stores the 4 options.
QuizAttempt   - a record of the user taking a quiz: score + timestamp,
                so "quiz history" and "retake" features have something
                to read from.
"""

import json
from datetime import datetime
from app.extensions import db


class Quiz(db.Model):
    __tablename__ = "quizzes"

    id = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(db.Integer, db.ForeignKey("documents.id"), nullable=False)
    title = db.Column(db.String(255), default="Untitled Quiz")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    questions = db.relationship("QuizQuestion", backref="quiz", cascade="all, delete-orphan")
    attempts = db.relationship("QuizAttempt", backref="quiz", cascade="all, delete-orphan")

    @property
    def active_questions(self):
        """Questions of supported types (hides legacy fill-in-the-blank rows)."""
        return [q for q in self.questions if q.question_type in ("mcq", "true_false")]


class QuizQuestion(db.Model):
    __tablename__ = "quiz_questions"

    id = db.Column(db.Integer, primary_key=True)
    quiz_id = db.Column(db.Integer, db.ForeignKey("quizzes.id"), nullable=False)
    question_type = db.Column(db.String(20), nullable=False)   # mcq | true_false
    question_text = db.Column(db.Text, nullable=False)
    correct_answer = db.Column(db.Text, nullable=False)
    choices_json = db.Column(db.Text, nullable=True)           # JSON list, MCQ only

    def get_choices(self):
        return json.loads(self.choices_json) if self.choices_json else []

    def set_choices(self, choices_list):
        self.choices_json = json.dumps(choices_list)

    def to_dict(self):
        return {
            "id": self.id,
            "type": self.question_type,
            "question": self.question_text,
            "choices": self.get_choices(),
        }


class QuizAttempt(db.Model):
    __tablename__ = "quiz_attempts"

    id = db.Column(db.Integer, primary_key=True)
    quiz_id = db.Column(db.Integer, db.ForeignKey("quizzes.id"), nullable=False)
    score = db.Column(db.Integer, nullable=False)
    total_questions = db.Column(db.Integer, nullable=False)
    taken_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "score": self.score,
            "total": self.total_questions,
            "percentage": round((self.score / self.total_questions) * 100, 1) if self.total_questions else 0,
            "taken_at": self.taken_at.strftime("%Y-%m-%d %H:%M"),
        }
