from app.scoring import evaluate

def test_evaluate_computes_metrics_evidence_accuracy_misses_and_unscored(scoring_fixture):
    result = evaluate("dev", "v1", scoring_fixture["conn"], base_dir=scoring_fixture["base_dir"])

    assert result["unscored_count"] == 1
    assert result["signals"]["appointment_booked"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "evidence_accuracy": 1.0}
    assert result["signals"]["purchase_made"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "evidence_accuracy": 0.0}
    assert result["signals"]["complaint"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "evidence_accuracy": 0.0}
    assert result["signals"]["cancellation_request"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "evidence_accuracy": 0.0}
    assert result["misses"] == [
        {"call_id": "dev_002", "signal": "purchase_made", "predicted": True, "actual": False,
         "evidence_lines": [0], "reason": "caller agreed to pay"},
    ]
