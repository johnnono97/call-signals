import openai
from openai import OpenAI
from app.config import get_settings
from app.models import CallAnalysis

def get_openai_client() -> OpenAI:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=settings.openai_api_key, max_retries=0)

def call_model(client, model: str, messages: list[dict]) -> CallAnalysis:
    try:
        response = client.beta.chat.completions.parse(
            model=model,
            messages=messages,
            response_format=CallAnalysis,
            temperature=0,
        )
    except openai.AuthenticationError as exc:
        # don't echo the (redacted) key fragment OpenAI embeds in this error's message
        raise ValueError("OpenAI authentication failed") from exc
    message = response.choices[0].message
    if message.parsed is None:
        raise ValueError("Model returned no parsed output (refusal or truncation)")
    return message.parsed
