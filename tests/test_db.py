from app.db import init_db, has_all_signals_saved, save_analysis, get_predictions_for_call, get_predictions_for_dataset
from tests.helpers import make_call_analysis

def test_init_db_creates_predictions_table(tmp_path):
    conn = init_db(str(tmp_path / "t.db"))
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'").fetchone()
    assert row is not None

def test_has_all_signals_saved_false_initially(tmp_path):
    conn = init_db(str(tmp_path / "t.db"))
    assert has_all_signals_saved(conn, "dev_001", "v1") is False

def test_save_analysis_inserts_four_rows_and_round_trips_types(tmp_path):
    conn = init_db(str(tmp_path / "t.db"))
    analysis = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [1, 2], "reason": "booked Monday"})
    save_analysis(conn, "dev_001", "v1", analysis)
    assert has_all_signals_saved(conn, "dev_001", "v1") is True
    rows = get_predictions_for_call(conn, "dev_001")
    assert len(rows) == 4
    booked = next(r for r in rows if r["signal"] == "appointment_booked")
    assert booked["value"] is True
    assert booked["evidence_lines"] == [1, 2]
    assert booked["prompt_version"] == "v1"

def test_save_analysis_distinguishes_prompt_versions(tmp_path):
    conn = init_db(str(tmp_path / "t.db"))
    save_analysis(conn, "dev_001", "v1", make_call_analysis())
    save_analysis(conn, "dev_001", "v2", make_call_analysis())
    assert has_all_signals_saved(conn, "dev_001", "v1") is True
    assert has_all_signals_saved(conn, "dev_001", "v3") is False
    assert len(get_predictions_for_call(conn, "dev_001")) == 8

def test_get_predictions_for_dataset_keys_by_call_and_signal(tmp_path):
    conn = init_db(str(tmp_path / "t.db"))
    save_analysis(conn, "dev_001", "v1", make_call_analysis())
    save_analysis(conn, "dev_002", "v1", make_call_analysis())
    preds = get_predictions_for_dataset(conn, ["dev_001", "dev_002"], "v1")
    assert len(preds) == 8
    assert preds[("dev_001", "appointment_booked")]["value"] is False
