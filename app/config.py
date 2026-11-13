"""
config.py
---------
Central configuration. Every path, model name and tunable lives here.
"""

import os
from datetime import timedelta

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class Config:
    # --- Flask ---
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
    DEBUG = os.environ.get("FLASK_DEBUG", "1") == "1"

    # --- Sessions & cookies (login) ---
    # The session cookie is signed with SECRET_KEY, so set a real random value
    # in production:  SECRET_KEY=<long random string>
    PERMANENT_SESSION_LIFETIME = timedelta(days=7)
    SESSION_COOKIE_HTTPONLY = True        # JavaScript cannot read the cookie
    SESSION_COOKIE_SAMESITE = "Lax"       # not sent on cross-site POSTs (CSRF defence)
    # Only send cookies over HTTPS when deployed (set COOKIE_SECURE=1 on Render).
    SESSION_COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "0") == "1"
    # "Remember me" cookie (survives closing the browser)
    REMEMBER_COOKIE_DURATION = timedelta(days=14)
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_SECURE = SESSION_COOKIE_SECURE
    MIN_PASSWORD_LENGTH = 8

    # Times are stored in the database as UTC and converted to this timezone
    # only when displayed. Any IANA name works, e.g. "Asia/Kolkata", "America/New_York".
    DISPLAY_TIMEZONE = os.environ.get("DISPLAY_TIMEZONE", "Asia/Kathmandu")

    # Comma-separated usernames that are made admins when they log in, e.g.
    #   ADMIN_USERNAMES=alice,bob      (or use:  flask --app run make-admin alice)
    ADMIN_USERNAMES = {u.strip().lower() for u in os.environ.get("ADMIN_USERNAMES", "").split(",") if u.strip()}

    # --- Database (SQLite) ---
    DATABASE_DIR = os.path.join(BASE_DIR, "database")
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(DATABASE_DIR, 'app.db')}"
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # --- File uploads ---
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    ALLOWED_EXTENSIONS = {"pdf", "docx", "txt", "pptx"}
    MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB

    # --- Chunking (sentence-aware) ---
    CHUNK_TARGET_WORDS = 90     # a chunk grows until it reaches this many words
    CHUNK_MAX_WORDS = 140       # hard ceiling per chunk

    # --- Retrieval (RAG) ---
    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    TOP_K_CHUNKS = 8            # chunks retrieved when the user gives a focus topic

    # --- Generation model ---
    # Your fine-tuned model (from colab_training/finetune_flan_t5.py). If the
    # folder is missing the app falls back to public google/flan-t5-base with
    # a natural-language prompt, which works but is noticeably weaker.
    FINE_TUNED_MODEL_DIR = os.path.join(BASE_DIR, "ml_models", "flan_t5_qg_finetuned")
    BASE_MODEL_NAME = "google/flan-t5-base"
    MAX_INPUT_TOKENS = 320
    GENERATION_BATCH_SIZE = 8
    GENERATION_NUM_BEAMS = 4
    QG_RETURN_SEQUENCES = 3     # question candidates per answer (best passing the check wins)
    QG_MAX_NEW_TOKENS = 40
    DISTRACTOR_MAX_NEW_TOKENS = 48

    # --- Quality control ---
    # A small extractive-QA model re-answers every generated question from
    # its source text; questions it can't answer correctly are discarded.
    VERIFIER_MODEL_NAME = "distilbert-base-cased-distilled-squad"
    VERIFY_MIN_F1 = 0.5         # token-F1 needed to accept a question
    VERIFY_FALLBACK_F1 = 0.3    # unused by default now - kept as a documented, available knob
    QUESTION_SIMILARITY_THRESHOLD = 0.85   # cosine sim above this = duplicate question

    # --- Pipeline sizing ---
    CANDIDATE_OVERSAMPLE = 4.0  # candidate answers tried per item wanted - higher = broader
                                # document coverage per request, at some generation-time cost
    MAX_CANDIDATES = 90
    DEFINITION_SHARE = 0.5      # at most this share of items are rule-based definition cards
    ITEMS_PER_GENERATION = 8


def ensure_directories():
    for path in [Config.DATABASE_DIR, Config.UPLOAD_FOLDER, os.path.join(BASE_DIR, "ml_models")]:
        os.makedirs(path, exist_ok=True)
