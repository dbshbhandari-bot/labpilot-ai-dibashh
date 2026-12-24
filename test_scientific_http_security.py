from io import BytesIO
from unittest.mock import patch

import pytest

from app import create_app


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setenv(
        "LABPILOT_SECRET_KEY",
        "temporary-security-testing-key"
    )

    with patch("app.create_tables"):
        app = create_app()

    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client


def test_scientific_workspace_accessible(client):

    response = client.get("/scientific-data/")

    assert response.status_code == 200


def test_upload_without_csrf_token_rejected(client):

    response = client.post(
        "/scientific-data/upload",
        data={
            "dataset": (
                BytesIO(b"Measurement\n10\n20\n30\n"),
                "test.csv"
            )
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400
    assert b"CSRF" in response.data


def test_oversized_http_request_rejected(client):

    oversized_data = BytesIO(
        b"A" * (6 * 1024 * 1024 + 1)
    )

    response = client.post(
        "/scientific-data/upload",
        data={
            "dataset": (
                oversized_data,
                "oversized.csv"
            )
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 413
    assert b"The uploaded request is too large" in response.data


def test_valid_upload_with_csrf_token(client):

    from flask_wtf.csrf import generate_csrf

    with client.application.test_request_context():
        from flask import session

        token = generate_csrf()
        session_token = session["csrf_token"]

    with client.session_transaction() as session:
        session["csrf_token"] = session_token

    response = client.post(
        "/scientific-data/upload",
        data={
            "csrf_token": token,
            "dataset": (
                BytesIO(
                    b"Measurement\n10\n20\n30\n40\n50\n"
                ),
                "valid.csv"
            )
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 200