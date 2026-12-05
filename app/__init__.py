"""
app/__init__.py
------------------
Flask application factory. Wires together config, the SQLAlchemy
extension, database table creation, and the three route blueprints.
Using the factory pattern (instead of a single global `app`) is the
standard, testable way to structure a Flask project.
"""

from flask import Flask, jsonify

from app.config import Config, ensure_directories
from app.extensions import db, login_manager


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    @app.route("/health")
    def health():
        return jsonify({"status": "healthy"}), 200

    ensure_directories()

    from app.timeutils import register_time_filter
    register_time_filter(app)

    db.init_app(app)
    login_manager.init_app(app)

    # Register blueprints (controllers)
    from app.routes.auth_routes import auth_bp
    from app.routes.admin_routes import admin_bp
    from app.routes.upload_routes import upload_bp
    from app.routes.study_routes import study_bp
    from app.routes.quiz_routes import quiz_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(study_bp)
    app.register_blueprint(quiz_bp)

    # Create tables on first run (fine for SQLite / college-project scale;
    # a production app would use Flask-Migrate instead)
    with app.app_context():
        from app import models  # noqa: F401  (ensures models are registered)
        db.create_all()
        _upgrade_legacy_schema()

    _register_cli(app)

    return app


def _upgrade_legacy_schema():
    """
    db.create_all() creates the new `users` table but never alters existing
    tables. If app.db was created before login existed, `documents` has no
    `user_id` column - add it so old databases keep working.
    """
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    if "user_id" not in [c["name"] for c in inspector.get_columns("documents")]:
        with db.engine.begin() as conn:
            conn.execute(text("ALTER TABLE documents ADD COLUMN user_id INTEGER REFERENCES users(id)"))
    if "content_hash" not in [c["name"] for c in inspector.get_columns("documents")]:
        with db.engine.begin() as conn:
            conn.execute(text("ALTER TABLE documents ADD COLUMN content_hash VARCHAR(64)"))
    if "is_admin" not in [c["name"] for c in inspector.get_columns("users")]:
        with db.engine.begin() as conn:
            conn.execute(text("ALTER TABLE users ADD COLUMN is_admin BOOLEAN NOT NULL DEFAULT 0"))


def _register_cli(app):
    """Adds:  flask --app run make-admin <username> [--revoke]"""
    import click
    from sqlalchemy import func
    from app.models import User

    @app.cli.command("make-admin")
    @click.argument("username")
    @click.option("--revoke", is_flag=True, help="Remove admin rights instead of granting them.")
    def make_admin(username, revoke):
        user = User.query.filter(func.lower(User.username) == username.lower()).first()
        if user is None:
            raise click.ClickException(f"No user named '{username}'. Register that account first.")
        user.is_admin = not revoke
        db.session.commit()
        click.echo(f"{user.username} is {'no longer' if revoke else 'now'} an admin.")
