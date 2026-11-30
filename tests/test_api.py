from fastapi.testclient import TestClient
from app.api import app, get_client, get_db_connection, get_app_settings
from app.config import Settings
from app.db import save_analysis
from tests.helpers import make_call_analysis, make_fake_client

def _settings(tmp_path):
    return Settings(openai_api_key="sk-test", openai_model="gpt-4o-mini",
                     db_path=str(tmp_path / "unused.db"), prompts_dir=str(tmp_path), base_dir=str(tmp_path))

def test_analyze_endpoint_returns_result(tmp_path):
    (tmp_path / "v1.txt").write_text("Determine the 4 signals.")
    expected = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [0], "reason": "booked"})
    app.dependency_overrides[get_client] = lambda: make_fake_client(expected)
    app.dependency_overrides[get_app_settings] = lambda: _settings(tmp_path)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent", "text": "Hi"}],
        "prompt_version": "v1",
    })
    assert response.status_code == 200
    assert response.json()["appointment_booked"]["value"] is True

def test_analyze_endpoint_rejects_invalid_body_without_calling_client(tmp_path):
    spy = make_fake_client(make_call_analysis())
    app.dependency_overrides[get_client] = lambda: spy
    app.dependency_overrides[get_app_settings] = lambda: _settings(tmp_path)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent"}],  # missing "text"
        "prompt_version": "v1",
    })
    assert response.status_code == 422
    assert spy.last_kwargs is None

def test_analyze_endpoint_returns_422_for_missing_prompt_version(tmp_path):
    # no v1.txt written under tmp_path, so load_prompt_text raises FileNotFoundError
    app.dependency_overrides[get_client] = lambda: make_fake_client(make_call_analysis())
    app.dependency_overrides[get_app_settings] = lambda: _settings(tmp_path)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent", "text": "Hi"}],
        "prompt_version": "missing_version",
    })
    assert response.status_code == 422

def test_analyze_endpoint_returns_502_for_model_side_failure(tmp_path):
    (tmp_path / "v1.txt").write_text("Determine the 4 signals.")
    app.dependency_overrides[get_client] = lambda: make_fake_client(RuntimeError("api down"))
    app.dependency_overrides[get_app_settings] = lambda: _settings(tmp_path)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent", "text": "Hi"}],
        "prompt_version": "v1",
    })
    assert response.status_code == 502

def test_analyze_endpoint_returns_503_when_api_key_missing(monkeypatch):
    # No override for get_client: the real get_client -> get_openai_client chain
    # runs and should turn the missing-key RuntimeError into a 503, not a bare 500.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent", "text": "Hi"}],
        "prompt_version": "v1",
    })
    assert response.status_code == 503

def test_calls_endpoint_aggregates_across_prompt_versions(db_conn):
    save_analysis(db_conn, "dev_001", "v1", make_call_analysis())
    save_analysis(db_conn, "dev_001", "v2", make_call_analysis())
    app.dependency_overrides[get_db_connection] = lambda: db_conn
    client = TestClient(app)
    response = client.get("/calls/dev_001")
    assert response.status_code == 200
    versions = {row["prompt_version"] for row in response.json()}
    assert versions == {"v1", "v2"}
    assert len(response.json()) == 8

def test_calls_endpoint_404_when_not_found(db_conn):
    app.dependency_overrides[get_db_connection] = lambda: db_conn
    client = TestClient(app)
    response = client.get("/calls/unknown_001")
    assert response.status_code == 404

def test_eval_endpoint_returns_scoring_result(scoring_fixture):
    app.dependency_overrides[get_db_connection] = lambda: scoring_fixture["conn"]
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        openai_api_key="sk-test", openai_model="gpt-4o-mini",
        db_path="unused.db", prompts_dir="unused", base_dir=str(scoring_fixture["base_dir"]))
    client = TestClient(app)
    response = client.get("/eval", params={"dataset": "dev", "prompt_version": "v1"})
    assert response.status_code == 200
    body = response.json()
    assert body["unscored_count"] == 1
    assert body["signals"]["appointment_booked"]["precision"] == 1.0

def test_eval_endpoint_rejects_invalid_dataset(scoring_fixture):
    app.dependency_overrides[get_db_connection] = lambda: scoring_fixture["conn"]
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        openai_api_key="sk-test", openai_model="gpt-4o-mini",
        db_path="unused.db", prompts_dir="unused", base_dir=str(scoring_fixture["base_dir"]))
    client = TestClient(app)
    response = client.get("/eval", params={"dataset": "bogus", "prompt_version": "v1"})
    assert response.status_code == 422
