"""
run.py
--------
Entry point. Run with:  python run.py
(Render deployment uses gunicorn instead — see README.md)
"""

from app import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
