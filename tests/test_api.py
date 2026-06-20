from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)


def test_health():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "single_policy" in body


def test_route_endpoint_structure_or_503():
    # If a policy has been trained, expect a route; otherwise a clean 503.
    r = client.get("/patrol/route")
    assert r.status_code in (200, 503)
    if r.status_code == 200:
        body = r.json()
        assert "route" in body and "collected_interdiction_value" in body
