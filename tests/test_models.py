import pytest
from pydantic import ValidationError
from app.models import SignalResult, CallAnalysis, SIGNAL_NAMES

def test_signal_names_constant():
    assert SIGNAL_NAMES == ("appointment_booked", "purchase_made", "complaint", "cancellation_request")

def test_valid_signal_result_constructs():
    r = SignalResult(value=True, evidence_lines=[2], reason="caller booked Monday at 10am")
    assert r.value is True
    assert r.evidence_lines == [2]

def test_empty_reason_rejected():
    with pytest.raises(ValidationError):
        SignalResult(value=False, evidence_lines=[], reason="")

def test_true_value_requires_evidence():
    with pytest.raises(ValidationError):
        SignalResult(value=True, evidence_lines=[], reason="booked it")

def test_false_value_with_evidence_allowed():
    r = SignalResult(value=False, evidence_lines=[2], reason="mentioned but not booked")
    assert r.evidence_lines == [2]

def test_call_analysis_requires_all_four_signals():
    with pytest.raises(ValidationError):
        CallAnalysis(appointment_booked={"value": False, "evidence_lines": [], "reason": "x"})
