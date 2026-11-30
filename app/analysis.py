from app.rendering import load_prompt_text, build_messages
from app.llm import call_model
from app.validation import check_line_numbers_in_range
from app.models import CallAnalysis


def analyze(turns: list[dict], prompt_version: str, client, model: str, prompts_dir: str = "prompts") -> CallAnalysis:
    prompt_text = load_prompt_text(prompt_version, prompts_dir)
    messages = build_messages(prompt_text, turns)
    result = call_model(client, model, messages)
    check_line_numbers_in_range(result, len(turns))
    return result
