import os
from dataclasses import dataclass

@dataclass
class Settings:
    openai_api_key: str | None
    openai_model: str
    db_path: str
    prompts_dir: str
    base_dir: str

def get_settings() -> Settings:
    return Settings(
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
        openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        db_path=os.environ.get("DB_PATH", "calls_db.db"),
        prompts_dir=os.environ.get("PROMPTS_DIR", "prompts"),
        base_dir=os.environ.get("BASE_DIR", "."),
    )
