import pytest
from app.rendering import render_transcript, load_prompt_text, build_messages


def test_render_transcript_numbers_from_zero():
    turns = [{"speaker": "agent", "text": "Hi"}, {"speaker": "caller", "text": "Hello"}]
    assert render_transcript(turns) == "0: agent: Hi\n1: caller: Hello"


def test_render_transcript_empty():
    assert render_transcript([]) == ""


def test_load_prompt_text_reads_file(tmp_path):
    (tmp_path / "v1.txt").write_text("Be careful about trick cases.")
    assert load_prompt_text("v1", tmp_path) == "Be careful about trick cases."


def test_load_prompt_text_reads_non_ascii_as_utf8(tmp_path):
    (tmp_path / "v1.txt").write_text(
        "Watch for curly quotes ’ and em dashes — in the transcript.",
        encoding="utf-8",
    )
    assert load_prompt_text("v1", tmp_path) == (
        "Watch for curly quotes ’ and em dashes — in the transcript."
    )


def test_load_prompt_text_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_prompt_text("v2", tmp_path)


def test_build_messages_structure():
    turns = [{"speaker": "agent", "text": "Hi"}]
    messages = build_messages("SYSTEM TEXT", turns)
    assert messages == [
        {"role": "system", "content": "SYSTEM TEXT"},
        {"role": "user", "content": "0: agent: Hi"},
    ]
