import pytest
from app.models import CallAnalysis
from app.validation import check_line_numbers_in_range, LineRangeError

def _analysis(evidence_lines=None, value=True):
    evidence_lines = evidence_lines if evidence_lines is not None else [0]
    blank = {"value": False, "evidence_lines": [], "reason": "n/a"}
    return CallAnalysis(
        appointment_booked={"value": value, "evidence_lines": evidence_lines, "reason": "because"},
        purchase_made=blank,
        complaint=blank,
        cancellation_request=blank,
    )

def test_accepts_in_range_indices():
    check_line_numbers_in_range(_analysis([0, 2]), num_turns=3)

def test_rejects_out_of_range_index():
    with pytest.raises(LineRangeError):
        check_line_numbers_in_range(_analysis([3]), num_turns=3)

def test_rejects_negative_index():
    with pytest.raises(LineRangeError):
        check_line_numbers_in_range(_analysis([-1]), num_turns=3)

def test_rejects_any_index_when_zero_turns():
    with pytest.raises(LineRangeError):
        check_line_numbers_in_range(_analysis([0]), num_turns=0)

def test_accepts_all_false_empty_evidence_with_zero_turns():
    check_line_numbers_in_range(_analysis([], value=False), num_turns=0)
