import json
from app.data_io import load_jsonl, load_transcripts, load_labels

def _write(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records))

def test_load_jsonl_parses_each_line(tmp_path):
    p = tmp_path / "x.jsonl"
    _write(p, [{"a": 1}, {"a": 2}])
    assert load_jsonl(p) == [{"a": 1}, {"a": 2}]

def test_load_transcripts_keys_by_call_id(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write(data_dir / "transcripts_dev.jsonl", [
        {"call_id": "dev_001", "business_type": "x", "business_name": "x", "turns": []},
    ])
    result = load_transcripts("dev", base_dir=tmp_path)
    assert set(result) == {"dev_001"}
    assert result["dev_001"]["business_type"] == "x"

def test_load_labels_keys_by_call_id(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write(data_dir / "labels_dev.jsonl", [
        {"call_id": "dev_001", "signals": {}, "evidence_turns": {}},
    ])
    result = load_labels("dev", base_dir=tmp_path)
    assert set(result) == {"dev_001"}
