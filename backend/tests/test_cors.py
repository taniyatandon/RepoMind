import pytest
from starlette.testclient import TestClient

from app.config import settings
from app.main import app


@pytest.fixture
def test_client():
    with TestClient(app) as client:
        yield client


def test_cors_allowed_origins_preflight(test_client):
    """Verifies all configured frontend origins succeed in CORS preflight."""
    for origin in settings.CORS_ORIGINS:
        response = test_client.options(
            "/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == origin
        assert response.headers.get("access-control-allow-credentials") == "true"


def test_cors_disallowed_origin_rejected(test_client):
    """Verifies unconfigured/wildcard origins are rejected and not granted CORS headers."""
    disallowed_origin = "http://malicious-website.example.com"
    response = test_client.options(
        "/health",
        headers={
            "Origin": disallowed_origin,
            "Access-Control-Request-Method": "GET",
        },
    )
    # Preflight from disallowed origin must not receive Access-Control-Allow-Origin
    assert response.headers.get("access-control-allow-origin") is None

    # Simple request from disallowed origin must not receive Access-Control-Allow-Origin
    get_response = test_client.get(
        "/health",
        headers={"Origin": disallowed_origin},
    )
    assert get_response.headers.get("access-control-allow-origin") is None


def test_cors_methods_and_headers_allowed(test_client):
    """Verifies configured methods and headers are permitted for valid origins."""
    origin = settings.CORS_ORIGINS[0]
    response = test_client.options(
        "/api/auth/login",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == origin
    assert response.headers.get("access-control-allow-credentials") == "true"
    allow_methods = response.headers.get("access-control-allow-methods", "")
    assert "POST" in allow_methods or "*" in allow_methods
