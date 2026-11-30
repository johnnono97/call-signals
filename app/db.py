import sqlite3
import json
from datetime import datetime
from pathlib import Path
from app.models import CallAnalysis, SIGNAL_NAMES

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    call_id TEXT NOT NULL,
    signal TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    value INTEGER NOT NULL,
    evidence_lines TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(call_id, signal, prompt_version)
)
"""


def init_db(db_path: str) -> sqlite3.Connection:
    """Initialize the database and create the predictions table if it doesn't exist."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def has_all_signals_saved(conn: sqlite3.Connection, call_id: str, prompt_version: str) -> bool:
    """Check if all 4 signals are saved for a given call and prompt version."""
    row = conn.execute(
        "SELECT COUNT(*) as count FROM predictions WHERE call_id = ? AND prompt_version = ?",
        (call_id, prompt_version)
    ).fetchone()
    return row["count"] == len(SIGNAL_NAMES)


def save_analysis(conn: sqlite3.Connection, call_id: str, prompt_version: str, analysis: CallAnalysis) -> None:
    """Save a CallAnalysis to the database in a single transaction."""
    created_at = datetime.utcnow().isoformat()

    with conn:
        for signal_name in SIGNAL_NAMES:
            signal_result = getattr(analysis, signal_name)
            conn.execute(
                """INSERT INTO predictions
                   (call_id, signal, prompt_version, value, evidence_lines, reason, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    call_id,
                    signal_name,
                    prompt_version,
                    int(signal_result.value),
                    json.dumps(signal_result.evidence_lines),
                    signal_result.reason,
                    created_at
                )
            )


def get_predictions_for_call(conn: sqlite3.Connection, call_id: str) -> list[dict]:
    """Get all predictions for a specific call, any version."""
    rows = conn.execute(
        "SELECT * FROM predictions WHERE call_id = ? ORDER BY created_at",
        (call_id,)
    ).fetchall()

    result = []
    for row in rows:
        result.append({
            "call_id": row["call_id"],
            "signal": row["signal"],
            "prompt_version": row["prompt_version"],
            "value": bool(row["value"]),
            "evidence_lines": json.loads(row["evidence_lines"]),
            "reason": row["reason"],
            "created_at": row["created_at"]
        })

    return result


def get_predictions_for_dataset(
    conn: sqlite3.Connection,
    call_ids: list[str],
    prompt_version: str
) -> dict[tuple[str, str], dict]:
    """Get predictions for multiple calls, keyed by (call_id, signal)."""
    placeholders = ",".join("?" * len(call_ids))
    rows = conn.execute(
        f"SELECT * FROM predictions WHERE call_id IN ({placeholders}) AND prompt_version = ?",
        call_ids + [prompt_version]
    ).fetchall()

    result = {}
    for row in rows:
        key = (row["call_id"], row["signal"])
        result[key] = {
            "call_id": row["call_id"],
            "signal": row["signal"],
            "prompt_version": row["prompt_version"],
            "value": bool(row["value"]),
            "evidence_lines": json.loads(row["evidence_lines"]),
            "reason": row["reason"],
            "created_at": row["created_at"]
        }

    return result
