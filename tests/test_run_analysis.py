import json
from app.db import init_db, has_all_signals_saved
from scripts.run_analysis import run
from tests.helpers import make_call_analysis, make_fake_client

def _write_dataset(tmp_path, call_ids):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    records = [{"call_id": cid, "business_type": "x", "business_name": "x",
                "turns": [{"speaker": "agent", "text": "Hi"}]} for cid in call_ids]
    (data_dir / "transcripts_dev.jsonl").write_text("\n".join(json.dumps(r) for r in records))

def _prompts_dir(tmp_path):
    p = tmp_path / "prompts"
    p.mkdir()
    (p / "v1.txt").write_text("Determine the 4 signals.")
    return p

def test_run_analyzes_all_new_calls(tmp_path):
    _write_dataset(tmp_path, ["dev_001", "dev_002", "dev_003"])
    prompts_dir = _prompts_dir(tmp_path)
    conn = init_db(tmp_path / "t.db")
    client = make_fake_client(make_call_analysis())
    summary = run("dev", "v1", conn, client, "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    assert summary == {"analyzed": 3, "skipped": 0, "failed": []}
    assert all(has_all_signals_saved(conn, cid, "v1") for cid in ("dev_001", "dev_002", "dev_003"))

def test_run_skips_already_saved_calls(tmp_path):
    _write_dataset(tmp_path, ["dev_001", "dev_002", "dev_003"])
    prompts_dir = _prompts_dir(tmp_path)
    conn = init_db(tmp_path / "t.db")
    run("dev", "v1", conn, make_fake_client(make_call_analysis()), "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    second_client = make_fake_client(make_call_analysis())
    summary = run("dev", "v1", conn, second_client, "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    assert summary == {"analyzed": 0, "skipped": 3, "failed": []}
    assert second_client.last_kwargs is None

def test_run_counts_failed_without_saving(tmp_path):
    _write_dataset(tmp_path, ["dev_001", "dev_002"])
    prompts_dir = _prompts_dir(tmp_path)
    conn = init_db(tmp_path / "t.db")
    client = make_fake_client(RuntimeError("api down"))
    summary = run("dev", "v1", conn, client, "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    assert summary["analyzed"] == 0
    assert summary["skipped"] == 0
    assert {f["call_id"] for f in summary["failed"]} == {"dev_001", "dev_002"}
    assert all("api down" in f["error"] for f in summary["failed"])
    assert not has_all_signals_saved(conn, "dev_001", "v1")

def test_run_handles_missing_prompt_version_as_failure(tmp_path):
    _write_dataset(tmp_path, ["dev_001"])
    prompts_dir = _prompts_dir(tmp_path)  # only v1.txt exists
    conn = init_db(tmp_path / "t.db")
    client = make_fake_client(make_call_analysis())
    summary = run("dev", "v2", conn, client, "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    assert summary["analyzed"] == 0
    assert len(summary["failed"]) == 1
    assert summary["failed"][0]["call_id"] == "dev_001"
