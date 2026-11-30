import pytest
from app.llm import get_openai_client, call_model
from app.models import CallAnalysis
from tests.helpers import make_call_analysis, make_fake_client

def test_call_model_returns_parsed_analysis():
    expected = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [1], "reason": "caller confirmed a time"})
    client = make_fake_client(expected)
    result = call_model(client, "gpt-4o-mini", [{"role": "system", "content": "x"}])
    assert result == expected

def test_call_model_passes_model_messages_and_response_format():
    client = make_fake_client(make_call_analysis())
    messages = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    call_model(client, "gpt-4o-mini", messages)
    assert client.last_kwargs["model"] == "gpt-4o-mini"
    assert client.last_kwargs["messages"] == messages
    assert client.last_kwargs["response_format"] is CallAnalysis

def test_call_model_requests_temperature_zero_for_repeatable_results():
    client = make_fake_client(make_call_analysis())
    call_model(client, "gpt-4o-mini", [])
    assert client.last_kwargs["temperature"] == 0

def test_call_model_propagates_exception():
    client = make_fake_client(RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        call_model(client, "gpt-4o-mini", [])

def test_call_model_raises_value_error_when_parsed_is_none():
    client = make_fake_client(None)
    with pytest.raises(ValueError):
        call_model(client, "gpt-4o-mini", [])

def test_get_openai_client_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        get_openai_client()

def test_get_openai_client_returns_client_when_key_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert get_openai_client() is not None

def test_get_openai_client_disables_sdk_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert get_openai_client().max_retries == 0
