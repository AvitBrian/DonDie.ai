"""WSGI entry point: `gunicorn wsgi:app` (production) or `flask --app wsgi run` (development)."""

from dondie import create_app

app = create_app()
