A Python program that reads customer phone-call transcripts, uses an LLM to detect whether the caller booked an appointment, made a purchase, complained, or asked to cancel (citing the line that proves each answer), and measures its own accuracy against labeled correct answers.

Tech stack:
* Python
* OpenAI API
* Pydantic
* SQLite
* FastAPI
* pytest
- Note: No frontend

Rules:
* Never edit the label files. Data is in data/. Label files: labels_dev.jsonl, labels_test.jsonl
* Never put an API key in code. API key comes from .env (OPENAI_API_KEY).
* Tests never call the real API
* Run pytest and show the outputbefore saying a task is done
* Build only what's in the approved plan. Ask before adding anything else.