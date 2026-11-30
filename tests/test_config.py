from app.config import get_settings

def test_get_settings_defaults(monkeypatch):
    for var in ("OPENAI_API_KEY", "OPENAI_MODEL", "DB_PATH", "PROMPTS_DIR", "BASE_DIR"):
        monkeypatch.delenv(var, raising=False)
    settings = get_settings()
    assert settings.openai_api_key is None
    assert settings.openai_model == "gpt-4o-mini"
    assert settings.db_path == "calls_db.db"
    assert settings.prompts_dir == "prompts"
    assert settings.base_dir == "."

def test_get_settings_reads_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
    monkeypatch.setenv("DB_PATH", "custom.db")
    monkeypatch.setenv("PROMPTS_DIR", "custom_prompts")
    monkeypatch.setenv("BASE_DIR", "/tmp/project")
    settings = get_settings()
    assert settings.openai_api_key == "sk-test"
    assert settings.openai_model == "gpt-4o"
    assert settings.db_path == "custom.db"
    assert settings.prompts_dir == "custom_prompts"
    assert settings.base_dir == "/tmp/project"
