"""
routes/auth_routes.py
-----------------------
Registration, login and logout.
  GET/POST /register   create an account, then send the user to the login page
  GET/POST /login      verify credentials, start a session cookie
  POST     /logout     end the session

How sessions work: after a successful login, Flask-Login stores the user's id
in Flask's signed session cookie. On each later request it reads that cookie,
loads the User, and exposes it as `current_user`. Ticking "Remember me" also
sets a longer-lived remember cookie so the login survives closing the browser.
"""

import re
from urllib.parse import urlparse

from flask import Blueprint, render_template, request, redirect, url_for, flash, session, current_app
from flask_login import login_user, logout_user, login_required, current_user
from sqlalchemy import func, or_

from app.config import Config
from app.extensions import db, login_manager
from app.models import User, Document

auth_bp = Blueprint("auth", __name__)

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@login_manager.user_loader
def load_user(user_id):
    """Called by Flask-Login on every request to turn the cookie's id into a User."""
    return db.session.get(User, int(user_id))


def _safe_next_url(target):
    """Only follow ?next= to a path on this site (blocks open-redirect attacks)."""
    if not target:
        return None
    parsed = urlparse(target)
    if parsed.scheme or parsed.netloc or not target.startswith("/") or target.startswith("//"):
        return None
    return target


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("upload.index"))

    form = {"username": "", "email": ""}
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        form = {"username": username, "email": email}

        errors = []
        if not USERNAME_RE.match(username):
            errors.append("Username must be 3-30 characters: letters, numbers, dots, dashes or underscores.")
        if not EMAIL_RE.match(email) or len(email) > 255:
            errors.append("Please enter a valid email address.")
        if len(password) < Config.MIN_PASSWORD_LENGTH:
            errors.append(f"Password must be at least {Config.MIN_PASSWORD_LENGTH} characters.")
        if password != confirm:
            errors.append("Passwords do not match.")
        if not errors:
            if User.query.filter(func.lower(User.username) == username.lower()).first():
                errors.append("That username is already taken.")
            if User.query.filter_by(email=email).first():
                errors.append("An account with that email already exists.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("register.html", form=form), 400

        first_user = User.query.count() == 0
        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.flush()

        if first_user:
            # Documents uploaded before accounts existed have no owner - give them
            # to the first person who registers so nothing is lost.
            Document.query.filter(Document.user_id.is_(None)).update({"user_id": user.id})
        db.session.commit()

        flash("Account created successfully! Please log in.", "success")
        return redirect(url_for("auth.login"))

    return render_template("register.html", form=form)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("upload.index"))

    next_url = _safe_next_url(request.values.get("next"))
    identifier = ""

    if request.method == "POST":
        identifier = request.form.get("identifier", "").strip()
        password = request.form.get("password", "")
        remember = request.form.get("remember") == "on"

        user = User.query.filter(
            or_(func.lower(User.username) == identifier.lower(), User.email == identifier.lower())
        ).first() if identifier else None

        # One generic message for both "no such user" and "wrong password"
        # so the form doesn't reveal which usernames/emails exist.
        if user is None or not user.check_password(password):
            flash("Invalid username/email or password.", "danger")
            return render_template("login.html", identifier=identifier, next_url=next_url), 401

        if user.username.lower() in Config.ADMIN_USERNAMES and not user.is_admin:
            user.is_admin = True
            db.session.commit()

        session.clear()
        login_user(user, remember=remember)
        session.permanent = True
        flash(f"Welcome back, {user.username}!", "success")
        return redirect(next_url or url_for("upload.index"))

    return render_template("login.html", identifier=identifier, next_url=next_url)


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    # NOTE: do not call session.clear() here. logout_user() marks the remember-me
    # cookie for deletion inside the session; clearing it would erase that mark,
    # the cookie would survive, and the user would be logged straight back in.
    # So we also delete the remember cookie explicitly on the response.
    flash("You have been logged out.", "info")
    response = redirect(url_for("auth.login"))
    response.delete_cookie(current_app.config.get("REMEMBER_COOKIE_NAME", "remember_token"))
    return response
