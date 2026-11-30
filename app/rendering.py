from pathlib import Path


def render_transcript(turns: list[dict]) -> str:
    return "\n".join(f"{i}: {t['speaker']}: {t['text']}" for i, t in enumerate(turns))


def load_prompt_text(prompt_version: str, prompts_dir: str) -> str:
    path = Path(prompts_dir) / f"{prompt_version}.txt"
    return path.read_text(encoding="utf-8")


def build_messages(prompt_text: str, turns: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": render_transcript(turns)},
    ]
