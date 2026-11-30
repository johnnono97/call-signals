import json
from pathlib import Path

DATASET_FILES = {
    "dev": {
        "transcripts": "data/transcripts_dev.jsonl",
        "labels": "data/labels_dev.jsonl",
    },
    "test": {
        "transcripts": "data/transcripts_test.jsonl",
        "labels": "data/labels_test.jsonl",
    },
}


def load_jsonl(path) -> list[dict]:
    """Load a JSONL file, parsing each non-blank line as JSON."""
    path = Path(path)
    records = []
    with open(path, 'r', encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_transcripts(dataset: str, base_dir: str = ".") -> dict[str, dict]:
    """Load transcripts and key by call_id."""
    path = Path(base_dir) / DATASET_FILES[dataset]["transcripts"]
    records = load_jsonl(path)
    return {record["call_id"]: record for record in records}


def load_labels(dataset: str, base_dir: str = ".") -> dict[str, dict]:
    """Load labels and key by call_id."""
    path = Path(base_dir) / DATASET_FILES[dataset]["labels"]
    records = load_jsonl(path)
    return {record["call_id"]: record for record in records}
