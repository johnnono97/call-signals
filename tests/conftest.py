import json
import pytest
from app.db import init_db, save_analysis
from tests.helpers import make_call_analysis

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
    return {"base_dir": tmp_path, "conn": conn}
