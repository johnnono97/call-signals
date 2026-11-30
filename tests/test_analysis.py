import pytest
from app.analysis import analyze
from app.validation import LineRangeError
from tests.helpers import make_call_analysis, make_fake_client

TURNS = [
    {"speaker": "agent", "text": "Hi"},
    {"speaker": "caller", "text": "I'd like Monday at 10am"},
    {"speaker": "agent", "text": "You're booked."},
]

def _prompts_dir(tmp_path, version="v1", text="Determine the 4 signals."):
    (tmp_path / f"{version}.txt").write_text(text)
    return tmp_path

def test_analyze_happy_path(tmp_path):
    prompts_dir = _prompts_dir(tmp_path)
    expected = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [1], "reason": "caller confirmed Monday 10am"})
    client = make_fake_client(expected)
    result = analyze(TURNS, "v1", client, "gpt-4o-mini", prompts_dir=prompts_dir)
    assert result == expected

def test_analyze_raises_filenotfound_for_missing_prompt_version(tmp_path):
    prompts_dir = _prompts_dir(tmp_path)
    client = make_fake_client(make_call_analysis())
    with pytest.raises(FileNotFoundError):
        analyze(TURNS, "v2", client, "gpt-4o-mini", prompts_dir=prompts_dir)

def test_analyze_raises_linerangeerror_for_out_of_range_evidence(tmp_path):
    prompts_dir = _prompts_dir(tmp_path)
    bad = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [99], "reason": "x"})
    client = make_fake_client(bad)
    with pytest.raises(LineRangeError):
        analyze(TURNS, "v1", client, "gpt-4o-mini", prompts_dir=prompts_dir)

def test_analyze_handles_empty_turns(tmp_path):
    prompts_dir = _prompts_dir(tmp_path)
    client = make_fake_client(make_call_analysis())
    result = analyze([], "v1", client, "gpt-4o-mini", prompts_dir=prompts_dir)
    assert result.appointment_booked.value is False
