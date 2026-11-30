from openai import OpenAI
from app.config import get_settings
from app.models import CallAnalysis

def get_openai_client() -> OpenAI:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=settings.openai_api_key)

def call_model(client, model: str, messages: list[dict]) -> CallAnalysis:
    response = client.beta.chat.completions.parse(
        model=model,
        messages=messages,
        response_format=CallAnalysis,
    )
    return response.choices[0].message.parsed
