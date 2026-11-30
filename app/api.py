from typing import Literal
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from app.analysis import analyze
from app.config import get_settings
from app.db import init_db, get_predictions_for_call
from app.llm import get_openai_client
from app.scoring import evaluate

load_dotenv()  # loaded once at API startup; get_settings() itself never loads .env

app = FastAPI()

def get_client():
    try:
        return get_openai_client()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set") from exc

def get_app_settings():
    return get_settings()

def get_db_connection():
    conn = init_db(get_app_settings().db_path)
    try:
        yield conn
    finally:
        conn.close()

class TurnIn(BaseModel):
    speaker: str
    text: str

class AnalyzeRequest(BaseModel):
    turns: list[TurnIn]
    prompt_version: str

@app.post("/analyze")
def post_analyze(body: AnalyzeRequest, client=Depends(get_client), settings=Depends(get_app_settings)):
    turns = [t.model_dump() for t in body.turns]
    try:
        result = analyze(turns, body.prompt_version, client, settings.openai_model, prompts_dir=settings.prompts_dir)
    except FileNotFoundError as exc:
        # the caller asked for a prompt_version that doesn't exist — their fault
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        # OpenAI error, LineRangeError, or a bad model response — not the caller's fault
        raise HTTPException(status_code=502, detail=str(exc))
    return result.model_dump()

@app.get("/calls/{call_id}")
def get_calls(call_id: str, conn=Depends(get_db_connection)):
    rows = get_predictions_for_call(conn, call_id)
    if not rows:
        raise HTTPException(status_code=404, detail="call not found")
    return rows

@app.get("/eval")
def get_eval(dataset: Literal["dev", "test"], prompt_version: str, conn=Depends(get_db_connection), settings=Depends(get_app_settings)):
    return evaluate(dataset, prompt_version, conn, base_dir=settings.base_dir)
