import sqlite3

from app.data_io import load_labels
from app.db import get_predictions_for_dataset
from app.models import SIGNAL_NAMES


def evaluate(dataset: str, prompt_version: str, conn: sqlite3.Connection, base_dir: str = ".") -> dict:
    """Score saved predictions for a dataset/prompt_version against labels.

    Computes per-signal precision/recall/F1/evidence_accuracy, a list of
    misses (predicted != actual), and a count of calls with no saved
    prediction at all under this prompt_version.
    """
    labels = load_labels(dataset, base_dir)
    call_ids = list(labels)
    preds = get_predictions_for_dataset(conn, call_ids, prompt_version)

    analyzed_call_ids = [
        call_id for call_id in call_ids
        if (call_id, SIGNAL_NAMES[0]) in preds
    ]
    unscored_count = len(call_ids) - len(analyzed_call_ids)

    signals = {}
    misses = []

    for signal in SIGNAL_NAMES:
        tp = fp = fn = tn = 0
        evidence_hits = 0
        evidence_total = 0

        for call_id in analyzed_call_ids:
            pred = preds[(call_id, signal)]
            predicted = pred["value"]
            actual = labels[call_id]["signals"][signal]

            if predicted and actual:
                tp += 1
                evidence_total += 1
                predicted_lines = set(pred["evidence_lines"])
                label_lines = set(labels[call_id]["evidence_turns"][signal])
                if predicted_lines & label_lines:
                    evidence_hits += 1
            elif predicted and not actual:
                fp += 1
            elif not predicted and actual:
                fn += 1
            else:
                tn += 1

            if predicted != actual:
                misses.append({
                    "call_id": call_id,
                    "signal": signal,
                    "predicted": predicted,
                    "actual": actual,
                    "evidence_lines": pred["evidence_lines"],
                    "reason": pred["reason"],
                })

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        evidence_accuracy = evidence_hits / evidence_total if evidence_total else 0.0

        signals[signal] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "evidence_accuracy": evidence_accuracy,
        }

    return {
        "signals": signals,
        "misses": misses,
        "unscored_count": unscored_count,
    }
