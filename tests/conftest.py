import json
import pytest
from app.api import app
from app.db import init_db, save_analysis
from tests.helpers import make_call_analysis


@pytest.fixture
def db_conn(tmp_path):
    """A fresh sqlite connection to a throwaway db file, closed on teardown."""
    conn = init_db(tmp_path / "t.db")
    yield conn
    conn.close()


@pytest.fixture(autouse=True)
def _clear_dependency_overrides():
    """Guarantee app.dependency_overrides is reset even if a test raises."""
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def _no_real_api_key(monkeypatch):
    """Remove any real OPENAI_API_KEY from the environment for every test.

    A real .env can be picked up by load_dotenv() during import (it is
    searched for up the directory tree), which would otherwise leak a real
    key into the test process. Tests that need a key present set one
    themselves via monkeypatch.setenv within the test body, which still
    works after this runs since monkeypatch is function-scoped.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def scoring_fixture(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    turns = [{"speaker": "agent", "text": "Hi"}, {"speaker": "caller", "text": "..."}]
    transcripts = [
        {"call_id": cid, "business_type": "x", "business_name": "x", "turns": turns}
        for cid in ("dev_001", "dev_002", "dev_003", "dev_004")
    ]
    (data_dir / "transcripts_dev.jsonl").write_text("\n".join(json.dumps(r) for r in transcripts))
    labels = [
        {"call_id": "dev_001", "signals": {"appointment_booked": True, "purchase_made": False, "complaint": False, "cancellation_request": False},
         "evidence_turns": {"appointment_booked": [1], "purchase_made": [], "complaint": [], "cancellation_request": []}},
        {"call_id": "dev_002", "signals": {"appointment_booked": False, "purchase_made": False, "complaint": False, "cancellation_request": False},
         "evidence_turns": {"appointment_booked": [], "purchase_made": [], "complaint": [], "cancellation_request": []}},
        {"call_id": "dev_003", "signals": {"appointment_booked": False, "purchase_made": False, "complaint": True, "cancellation_request": False},
         "evidence_turns": {"appointment_booked": [], "purchase_made": [], "complaint": [1], "cancellation_request": []}},
        {"call_id": "dev_004", "signals": {"appointment_booked": False, "purchase_made": False, "complaint": False, "cancellation_request": False},
         "evidence_turns": {"appointment_booked": [], "purchase_made": [], "complaint": [], "cancellation_request": []}},
    ]
    (data_dir / "labels_dev.jsonl").write_text("\n".join(json.dumps(r) for r in labels))

    conn = init_db(tmp_path / "t.db")
    save_analysis(conn, "dev_001", "v1", make_call_analysis(
        appointment_booked={"value": True, "evidence_lines": [1], "reason": "caller confirmed a time"}))
    save_analysis(conn, "dev_002", "v1", make_call_analysis(
        purchase_made={"value": True, "evidence_lines": [0], "reason": "caller agreed to pay"}))
    save_analysis(conn, "dev_003", "v1", make_call_analysis(
        complaint={"value": True, "evidence_lines": [0], "reason": "caller sounded upset"}))
    # dev_004 intentionally left unanalyzed for "v1"
    yield {"base_dir": tmp_path, "conn": conn}
    conn.close()
