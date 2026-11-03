from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel

from app.config import Settings
from app.main import app, get_model, get_settings

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_info_reports_the_model():
    assert client.get("/info").json()["model"] == "rules"


def test_summarize():
    response = client.post("/summarize", json={"text": "The app crashes on start. Since Monday."})
    assert response.status_code == 200
    assert response.json() == {"summary": "The app crashes on start."}


def test_summarize_stream_sends_tokens():
    with client.stream("POST", "/summarize/stream", json={"text": "Streaming works fine. Done."}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        body = "".join(response.iter_text())
    assert body == "Streaming works fine."


def test_triage():
    response = client.post("/triage", json={"text": "Urgent: invoice 42 charged twice."})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == {"category": "billing", "urgency": "high"}
    assert data["summary"] == "Urgent: invoice 42 charged twice."


def test_triage_rejects_blank_text_with_422():
    response = client.post("/triage", json={"text": "   "})
    assert response.status_code == 422
    assert "must not be empty" in response.json()["detail"]


def test_triage_batch():
    response = client.post("/triage/batch", json={"texts": ["Password reset email never arrives", "Hello there"]})
    assert response.status_code == 200
    labels = [item["label"]["category"] for item in response.json()["results"]]
    assert labels == ["account", "other"]


def test_input_limit_comes_from_settings():
    app.dependency_overrides[get_settings] = lambda: Settings(max_input_chars=5)
    try:
        response = client.post("/summarize", json={"text": "far too long"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 422
    assert "limit is 5" in response.json()["detail"]


def test_summarize_with_a_scripted_model():
    app.dependency_overrides[get_model] = lambda: FakeListChatModel(responses=["Scripted summary."])
    try:
        response = TestClient(app).post("/summarize", json={"text": "anything at all"})
    finally:
        app.dependency_overrides.clear()
    assert response.json() == {"summary": "Scripted summary."}
