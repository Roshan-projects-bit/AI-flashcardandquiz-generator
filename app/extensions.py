"""
extensions.py
-------------
Holds shared Flask extension instances (SQLAlchemy + Flask-Login).
Defining them here - separate from __init__.py and models/ - avoids
circular imports: models import `db` from here, and __init__.py
also imports them from here to call init_app(app).
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager

db = SQLAlchemy()

login_manager = LoginManager()
login_manager.login_view = "auth.login"            # where @login_required redirects to
login_manager.login_message = "Please log in to continue."
login_manager.login_message_category = "warning"
login_manager.session_protection = "basic"
