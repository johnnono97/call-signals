# Call Signals Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the signal-analysis pipeline, SQLite persistence, scoring, and FastAPI app described in the design doc.

**Architecture:** A small `app/` package with one module per concern (config, Pydantic models, line-range validation, data loading, prompt rendering, OpenAI call, shared analyze function, SQLite, scoring, FastAPI). A `scripts/run_analysis.py` CLI batch-processes `data/transcripts_{dev,test}.jsonl` through the shared analyze function and persists results; `app/api.py`'s `POST /analyze` runs the same function live without persisting. `app/scoring.py` reads persisted rows back out and compares them to the label files.

**Tech Stack:** Python, `openai` (structured outputs via `client.beta.chat.completions.parse`), Pydantic v2, `sqlite3` (stdlib), FastAPI + `TestClient`/`httpx`, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-call-signals-pipeline-design.md`

## Global Constraints

- Never edit `data/labels_dev.jsonl` or `data/labels_test.jsonl`.
- Never hardcode `OPENAI_API_KEY`; read it from `.env` / the environment.
- Tests never call the real OpenAI API — every test injects a fake client.
- Run the full `pytest` suite, and show its output, before any task is declared done.
- No retry logic anywhere (OpenAI API errors or validation failures) — a failure is caught once, logged (`call_id` + error), nothing is saved for that call, and it's counted.
- `prompt_version` is pure convention (= the prompt filename stem); no content-hash guard, no extra schema column for it.
- SQLite `predictions` table has `UNIQUE(call_id, signal, prompt_version)`; the 4 signal rows for one call are inserted in a single transaction, all-or-nothing.
- Scorecard (`scorecard_criteria.json`) is out of scope. No frontend.
- `POST /analyze` takes a raw transcript (`turns`) + `prompt_version` in the body and never writes to SQLite; only the batch path persists.
- `app.config.get_settings()` never calls `load_dotenv()` — `.env` is loaded exactly once, at the top of `scripts/run_analysis.py`'s `main()` and at `app/api.py` import time, so tests using `monkeypatch.delenv(...)` see real absence of a var instead of having a real `.env` file silently repopulate it.
- `init_db` opens its SQLite connection with `check_same_thread=False` (FastAPI serves requests from worker threads, and the same connection is reused across requests via dependency overrides in tests).

## Review Focus

- Unknown/missing `prompt_version` (no matching file under `prompts/`) must surface as an ordinary caught failure (batch runner: logged + counted; API: 4xx) — not an uncaught crash. Pinned in Task 9.
- An empty-turns transcript (`turns=[]`) must not crash rendering or the range check; any nonzero evidence line against zero turns must still be flagged as out of range. Pinned in Task 3 and Task 7.
- Precision/recall/F1/evidence-accuracy must return `0.0`, never raise `ZeroDivisionError`, when a signal has zero actual positives or zero predicted positives in the scored set. Pinned in Task 10.
- `GET /calls/{call_id}` for a call analyzed under more than one `prompt_version` must return rows from every version it was analyzed under, not just one. Pinned in Task 11.
- `POST /analyze` with a structurally invalid body (a turn missing `text`) must be rejected with 422 before the OpenAI client's `parse` method is ever invoked. Pinned in Task 11.

---

### Task 1: Project setup & config

**Files:**
- Create: `requirements.txt`
- Create: `prompts/.gitkeep`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `pytest.ini`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing (first task).
- Produces: `app.config.Settings` (dataclass: `openai_api_key: str | None`, `openai_model: str`, `db_path: str`, `prompts_dir: str`, `base_dir: str`) and `app.config.get_settings() -> Settings`, reading `OPENAI_API_KEY`, `OPENAI_MODEL` (default `"gpt-4o-mini"`), `DB_PATH` (default `"calls_db.db"`), `PROMPTS_DIR` (default `"prompts"`), `BASE_DIR` (default `"."`) from the environment on every call (not cached at import). `get_settings()` does **not** load `.env` itself — see Global Constraints; that happens once in the CLI (Task 9) and the API (Task 11).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_config.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app'` or `ImportError`)

- [ ] **Step 3: Implement `app/config.py`, `requirements.txt`, `prompts/.gitkeep`, `pytest.ini`**

```python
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
```

`requirements.txt`: `openai`, `pydantic`, `fastapi`, `uvicorn`, `httpx`, `python-dotenv`, `pytest`.
`pytest.ini`: `[pytest]` with `testpaths = tests` and `pythonpath = .` (so `tests/helpers.py` and `tests/conftest.py` can import from `app`/`scripts` and each other without package installation).
`prompts/.gitkeep`: empty file (the directory itself holds user-written prompt files, not committed content).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_config.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add requirements.txt prompts/.gitkeep app/__init__.py app/config.py pytest.ini tests/test_config.py
git commit -m "feat: add project scaffolding and env-based config"
```

---

### Task 2: Pydantic response models

**Files:**
- Create: `app/models.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `app.models.SignalResult` (`value: bool`, `evidence_lines: list[int]`, `reason: str`), `app.models.CallAnalysis` (fields `appointment_booked`, `purchase_made`, `complaint`, `cancellation_request`, each a `SignalResult`), and `app.models.SIGNAL_NAMES: tuple[str, ...]` = `("appointment_booked", "purchase_made", "complaint", "cancellation_request")`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_models.py
import pytest
from pydantic import ValidationError
from app.models import SignalResult, CallAnalysis, SIGNAL_NAMES

def test_signal_names_constant():
    assert SIGNAL_NAMES == ("appointment_booked", "purchase_made", "complaint", "cancellation_request")

def test_valid_signal_result_constructs():
    r = SignalResult(value=True, evidence_lines=[2], reason="caller booked Monday at 10am")
    assert r.value is True
    assert r.evidence_lines == [2]

def test_empty_reason_rejected():
    with pytest.raises(ValidationError):
        SignalResult(value=False, evidence_lines=[], reason="")

def test_true_value_requires_evidence():
    with pytest.raises(ValidationError):
        SignalResult(value=True, evidence_lines=[], reason="booked it")

def test_false_value_with_evidence_allowed():
    r = SignalResult(value=False, evidence_lines=[2], reason="mentioned but not booked")
    assert r.evidence_lines == [2]

def test_call_analysis_requires_all_four_signals():
    with pytest.raises(ValidationError):
        CallAnalysis(appointment_booked={"value": False, "evidence_lines": [], "reason": "x"})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_models.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.models'`)

- [ ] **Step 3: Implement `app/models.py`**

```python
from pydantic import BaseModel, field_validator, model_validator

SIGNAL_NAMES = ("appointment_booked", "purchase_made", "complaint", "cancellation_request")

class SignalResult(BaseModel):
    value: bool
    evidence_lines: list[int]
    reason: str

    @field_validator("reason")
    @classmethod
    def reason_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("reason must not be empty")
        return v

    @model_validator(mode="after")
    def evidence_required_if_true(self):
        if self.value and not self.evidence_lines:
            raise ValueError("evidence_lines must be non-empty when value is True")
        return self

class CallAnalysis(BaseModel):
    appointment_booked: SignalResult
    purchase_made: SignalResult
    complaint: SignalResult
    cancellation_request: SignalResult
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_models.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add app/models.py tests/test_models.py
git commit -m "feat: add CallAnalysis/SignalResult response models"
```

---

### Task 3: Line-number range validation

**Files:**
- Create: `app/validation.py`
- Test: `tests/test_validation.py`

**Interfaces:**
- Consumes: `app.models.CallAnalysis`, `app.models.SIGNAL_NAMES` (Task 2).
- Produces: `app.validation.LineRangeError(ValueError)` and `app.validation.check_line_numbers_in_range(analysis: CallAnalysis, num_turns: int) -> None`, raising `LineRangeError` if any cited evidence index is outside `range(num_turns)` (negative or `>= num_turns`), otherwise returning `None`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_validation.py
import pytest
from app.models import CallAnalysis
from app.validation import check_line_numbers_in_range, LineRangeError

def _analysis(evidence_lines=None, value=True):
    evidence_lines = evidence_lines if evidence_lines is not None else [0]
    blank = {"value": False, "evidence_lines": [], "reason": "n/a"}
    return CallAnalysis(
        appointment_booked={"value": value, "evidence_lines": evidence_lines, "reason": "because"},
        purchase_made=blank,
        complaint=blank,
        cancellation_request=blank,
    )

def test_accepts_in_range_indices():
    check_line_numbers_in_range(_analysis([0, 2]), num_turns=3)

def test_rejects_out_of_range_index():
    with pytest.raises(LineRangeError):
        check_line_numbers_in_range(_analysis([3]), num_turns=3)

def test_rejects_negative_index():
    with pytest.raises(LineRangeError):
        check_line_numbers_in_range(_analysis([-1]), num_turns=3)

def test_rejects_any_index_when_zero_turns():
    with pytest.raises(LineRangeError):
        check_line_numbers_in_range(_analysis([0]), num_turns=0)

def test_accepts_all_false_empty_evidence_with_zero_turns():
    check_line_numbers_in_range(_analysis([], value=False), num_turns=0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_validation.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.validation'`)

- [ ] **Step 3: Implement `check_line_numbers_in_range(analysis, num_turns)` in `app/validation.py`**

Iterate `SIGNAL_NAMES`, for each collect any `evidence_lines` entries not in `range(num_turns)`; if any are found across any signal, raise `LineRangeError` with a message listing the offending `(signal, index)` pairs.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_validation.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add app/validation.py tests/test_validation.py
git commit -m "feat: add evidence line-number range check"
```

---

### Task 4: Data loading

**Files:**
- Create: `app/data_io.py`
- Test: `tests/test_data_io.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `app.data_io.DATASET_FILES: dict[str, dict[str, str]]` (keys `"dev"`, `"test"`, each `{"transcripts": "data/transcripts_{name}.jsonl", "labels": "data/labels_{name}.jsonl"}`), `load_jsonl(path) -> list[dict]`, `load_transcripts(dataset: str, base_dir: str = ".") -> dict[str, dict]` (keyed by `call_id`, value = full parsed transcript record), `load_labels(dataset: str, base_dir: str = ".") -> dict[str, dict]` (keyed by `call_id`, value = full parsed label record).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_data_io.py
import json
from app.data_io import load_jsonl, load_transcripts, load_labels

def _write(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records))

def test_load_jsonl_parses_each_line(tmp_path):
    p = tmp_path / "x.jsonl"
    _write(p, [{"a": 1}, {"a": 2}])
    assert load_jsonl(p) == [{"a": 1}, {"a": 2}]

def test_load_transcripts_keys_by_call_id(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write(data_dir / "transcripts_dev.jsonl", [
        {"call_id": "dev_001", "business_type": "x", "business_name": "x", "turns": []},
    ])
    result = load_transcripts("dev", base_dir=tmp_path)
    assert set(result) == {"dev_001"}
    assert result["dev_001"]["business_type"] == "x"

def test_load_labels_keys_by_call_id(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write(data_dir / "labels_dev.jsonl", [
        {"call_id": "dev_001", "signals": {}, "evidence_turns": {}},
    ])
    result = load_labels("dev", base_dir=tmp_path)
    assert set(result) == {"dev_001"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_data_io.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.data_io'`)

- [ ] **Step 3: Implement `app/data_io.py`**

`load_jsonl` reads the file line by line, `json.loads` each non-blank line. `load_transcripts`/`load_labels` call `load_jsonl` on `Path(base_dir) / DATASET_FILES[dataset][...]` and build a `{record["call_id"]: record}` dict.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data_io.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add app/data_io.py tests/test_data_io.py
git commit -m "feat: add transcript/label jsonl loading"
```

---

### Task 5: Prompt loading & transcript rendering

**Files:**
- Create: `app/rendering.py`
- Test: `tests/test_rendering.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `render_transcript(turns: list[dict]) -> str` (one `"{0-based index}: {speaker}: {text}"` line per turn, joined with `"\n"`, `""` for an empty list), `load_prompt_text(prompt_version: str, prompts_dir: str) -> str` (reads `Path(prompts_dir) / f"{prompt_version}.txt"`, raises `FileNotFoundError` if absent), `build_messages(prompt_text: str, turns: list[dict]) -> list[dict]` (`[{"role": "system", "content": prompt_text}, {"role": "user", "content": render_transcript(turns)}]`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_rendering.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_rendering.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.rendering'`)

- [ ] **Step 3: Implement `app/rendering.py`**

```python
from pathlib import Path

def render_transcript(turns: list[dict]) -> str:
    return "\n".join(f"{i}: {t['speaker']}: {t['text']}" for i, t in enumerate(turns))

def load_prompt_text(prompt_version: str, prompts_dir: str) -> str:
    path = Path(prompts_dir) / f"{prompt_version}.txt"
    return path.read_text()

def build_messages(prompt_text: str, turns: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": render_transcript(turns)},
    ]
```

(`Path.read_text()` on a missing file already raises `FileNotFoundError` — no extra handling needed.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_rendering.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add app/rendering.py tests/test_rendering.py
git commit -m "feat: add prompt loading and transcript rendering"
```

---

### Task 6: OpenAI structured-output call

Verified against the installed SDK (`openai==1.54.0`): `client.beta.chat.completions.parse` exists; `client.chat.completions.parse` does **not**. Use the `beta` path below. If a future `requirements.txt` upgrade moves structured outputs off `beta`, re-check this before implementing.

**Files:**
- Create: `app/llm.py`
- Create: `tests/helpers.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `app.config.get_settings` (Task 1), `app.models.CallAnalysis` (Task 2).
- Produces: `get_openai_client() -> OpenAI` (raises `RuntimeError` if `settings.openai_api_key` is falsy), `call_model(client, model: str, messages: list[dict]) -> CallAnalysis` (calls `client.beta.chat.completions.parse(model=model, messages=messages, response_format=CallAnalysis)` and returns `.choices[0].message.parsed`). Also, in `tests/helpers.py` (plain importable functions, not pytest fixtures): `make_call_analysis(**overrides) -> CallAnalysis` and `make_fake_client(result) -> FakeClient` (`result` is either a `CallAnalysis` to return or an `Exception` instance to raise; `FakeClient` exposes `.beta.chat.completions.parse(**kwargs)` and records the last call's kwargs on `FakeClient.last_kwargs`), used by Tasks 7, 9, 10, 11.

- [ ] **Step 1: Write `tests/helpers.py`**

```python
# tests/helpers.py
from types import SimpleNamespace
from app.models import CallAnalysis

_DEFAULT_SIGNAL = {"value": False, "evidence_lines": [], "reason": "no evidence found"}

def make_call_analysis(**overrides) -> CallAnalysis:
    data = {name: dict(_DEFAULT_SIGNAL) for name in
            ("appointment_booked", "purchase_made", "complaint", "cancellation_request")}
    for signal, fields in overrides.items():
        data[signal] = {**_DEFAULT_SIGNAL, **fields}
    return CallAnalysis(**data)

class FakeClient:
    def __init__(self, result):
        self.result = result
        self.last_kwargs = None
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=self))

    def parse(self, **kwargs):
        self.last_kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=self.result))])

def make_fake_client(result) -> FakeClient:
    return FakeClient(result)
```

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_llm.py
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

def test_call_model_propagates_exception():
    client = make_fake_client(RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        call_model(client, "gpt-4o-mini", [])

def test_get_openai_client_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        get_openai_client()

def test_get_openai_client_returns_client_when_key_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert get_openai_client() is not None
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_llm.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.llm'`)

- [ ] **Step 4: Implement `app/llm.py`**

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_llm.py -v`
Expected: PASS (5 passed)

- [ ] **Step 6: Commit**

```bash
git add app/llm.py tests/helpers.py tests/test_llm.py
git commit -m "feat: add OpenAI structured-output call wrapper"
```

---

### Task 7: Shared analyze function

**Files:**
- Create: `app/analysis.py`
- Test: `tests/test_analysis.py`

**Interfaces:**
- Consumes: `load_prompt_text`, `build_messages` (Task 5); `call_model` (Task 6); `check_line_numbers_in_range`, `LineRangeError` (Task 3); `make_call_analysis`, `make_fake_client` (`tests/helpers.py`, Task 6).
- Produces: `analyze(turns: list[dict], prompt_version: str, client, model: str, prompts_dir: str = "prompts") -> CallAnalysis`, used by Task 9 (batch runner) and Task 11 (`POST /analyze`). Raises `FileNotFoundError` (missing prompt), whatever `call_model` raises, or `LineRangeError` (bad evidence index) — never retries, never swallows.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_analysis.py
import pytest
from app.analysis import analyze
from app.validation import LineRangeError
from tests.helpers import make_call_analysis, make_fake_client

TURNS = [
    {"speaker": "agent", "text": "Hi"},
    {"speaker": "caller", "text": "I'd like Monday at 10am"},
    {"speaker": "agent", "text": "You're booked."},
]

def _prompts_dir(tmp_path, version="v1", text="Determine the 4 signals."):
    (tmp_path / f"{version}.txt").write_text(text)
    return tmp_path

def test_analyze_happy_path(tmp_path):
    prompts_dir = _prompts_dir(tmp_path)
    expected = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [1], "reason": "caller confirmed Monday 10am"})
    client = make_fake_client(expected)
    result = analyze(TURNS, "v1", client, "gpt-4o-mini", prompts_dir=prompts_dir)
    assert result == expected

def test_analyze_raises_filenotfound_for_missing_prompt_version(tmp_path):
    prompts_dir = _prompts_dir(tmp_path)
    client = make_fake_client(make_call_analysis())
    with pytest.raises(FileNotFoundError):
        analyze(TURNS, "v2", client, "gpt-4o-mini", prompts_dir=prompts_dir)

def test_analyze_raises_linerangeerror_for_out_of_range_evidence(tmp_path):
    prompts_dir = _prompts_dir(tmp_path)
    bad = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [99], "reason": "x"})
    client = make_fake_client(bad)
    with pytest.raises(LineRangeError):
        analyze(TURNS, "v1", client, "gpt-4o-mini", prompts_dir=prompts_dir)

def test_analyze_handles_empty_turns(tmp_path):
    prompts_dir = _prompts_dir(tmp_path)
    client = make_fake_client(make_call_analysis())
    result = analyze([], "v1", client, "gpt-4o-mini", prompts_dir=prompts_dir)
    assert result.appointment_booked.value is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_analysis.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.analysis'`)

- [ ] **Step 3: Implement `analyze(...)` in `app/analysis.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_analysis.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add app/analysis.py tests/test_analysis.py
git commit -m "feat: add shared analyze function tying rendering, LLM call, and validation together"
```

---

### Task 8: SQLite persistence

**Files:**
- Create: `app/db.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Consumes: `app.models.CallAnalysis`, `app.models.SIGNAL_NAMES` (Task 2).
- Produces: `init_db(db_path: str) -> sqlite3.Connection` (opens via `sqlite3.connect(db_path, check_same_thread=False)` — FastAPI serves requests from worker threads — then creates the `predictions` table if absent and sets `row_factory = sqlite3.Row`), `has_all_signals_saved(conn, call_id: str, prompt_version: str) -> bool`, `save_analysis(conn, call_id: str, prompt_version: str, analysis: CallAnalysis) -> None` (inserts 4 rows in one transaction), `get_predictions_for_call(conn, call_id: str) -> list[dict]` (every row for that call, any version — each dict: `call_id`, `signal`, `prompt_version`, `value: bool`, `evidence_lines: list[int]`, `reason`, `created_at`), `get_predictions_for_dataset(conn, call_ids: list[str], prompt_version: str) -> dict[tuple[str, str], dict]` (keyed by `(call_id, signal)`, same row shape). Used by Tasks 9, 10, 11.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_db.py
from app.db import init_db, has_all_signals_saved, save_analysis, get_predictions_for_call, get_predictions_for_dataset
from tests.helpers import make_call_analysis

def test_init_db_creates_predictions_table(tmp_path):
    conn = init_db(tmp_path / "t.db")
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'").fetchone()
    assert row is not None

def test_has_all_signals_saved_false_initially(tmp_path):
    conn = init_db(tmp_path / "t.db")
    assert has_all_signals_saved(conn, "dev_001", "v1") is False

def test_save_analysis_inserts_four_rows_and_round_trips_types(tmp_path):
    conn = init_db(tmp_path / "t.db")
    analysis = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [1, 2], "reason": "booked Monday"})
    save_analysis(conn, "dev_001", "v1", analysis)
    assert has_all_signals_saved(conn, "dev_001", "v1") is True
    rows = get_predictions_for_call(conn, "dev_001")
    assert len(rows) == 4
    booked = next(r for r in rows if r["signal"] == "appointment_booked")
    assert booked["value"] is True
    assert booked["evidence_lines"] == [1, 2]
    assert booked["prompt_version"] == "v1"

def test_save_analysis_distinguishes_prompt_versions(tmp_path):
    conn = init_db(tmp_path / "t.db")
    save_analysis(conn, "dev_001", "v1", make_call_analysis())
    save_analysis(conn, "dev_001", "v2", make_call_analysis())
    assert has_all_signals_saved(conn, "dev_001", "v1") is True
    assert has_all_signals_saved(conn, "dev_001", "v3") is False
    assert len(get_predictions_for_call(conn, "dev_001")) == 8

def test_get_predictions_for_dataset_keys_by_call_and_signal(tmp_path):
    conn = init_db(tmp_path / "t.db")
    save_analysis(conn, "dev_001", "v1", make_call_analysis())
    save_analysis(conn, "dev_002", "v1", make_call_analysis())
    preds = get_predictions_for_dataset(conn, ["dev_001", "dev_002"], "v1")
    assert len(preds) == 8
    assert preds[("dev_001", "appointment_booked")]["value"] is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_db.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.db'`)

- [ ] **Step 3: Implement `app/db.py`**

Schema (module-level constant `SCHEMA`):
```sql
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    call_id TEXT NOT NULL,
    signal TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    value INTEGER NOT NULL,
    evidence_lines TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(call_id, signal, prompt_version)
)
```
`init_db` body: `conn = sqlite3.connect(str(db_path), check_same_thread=False); conn.row_factory = sqlite3.Row; conn.execute(SCHEMA); conn.commit(); return conn`. `save_analysis` opens one transaction (`with conn:`), inserts one row per name in `SIGNAL_NAMES` (`evidence_lines` as `json.dumps(...)`, `value` as `int(...)`, `created_at` as `datetime.utcnow().isoformat()`). `has_all_signals_saved` counts rows matching `(call_id, prompt_version)` and compares to `len(SIGNAL_NAMES)`. The two getters `json.loads` `evidence_lines` and `bool(...)` `value` back on the way out.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_db.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add app/db.py tests/test_db.py
git commit -m "feat: add SQLite predictions table and accessors"
```

---

### Task 9: Batch runner

**Files:**
- Create: `scripts/__init__.py`
- Create: `scripts/run_analysis.py`
- Test: `tests/test_run_analysis.py`

**Interfaces:**
- Consumes: `analyze` (Task 7); `init_db`, `has_all_signals_saved`, `save_analysis` (Task 8); `load_transcripts` (Task 4); `get_settings`, `get_openai_client` (Tasks 1, 6); `make_call_analysis`, `make_fake_client` (`tests/helpers.py`).
- Produces: `run(dataset: str, prompt_version: str, conn, client, model: str, prompts_dir: str, base_dir: str = ".") -> dict` (returns `{"analyzed": int, "skipped": int, "failed": [{"call_id": str, "error": str}, ...]}`), and `main(argv: list[str] | None = None) -> None` (argparse CLI with `--dataset {dev,test}` and `--prompt-version`, wiring real settings/db/client into `run(...)` and printing the summary).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_run_analysis.py
import json
from app.db import init_db, has_all_signals_saved
from scripts.run_analysis import run
from tests.helpers import make_call_analysis, make_fake_client

def _write_dataset(tmp_path, call_ids):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    records = [{"call_id": cid, "business_type": "x", "business_name": "x",
                "turns": [{"speaker": "agent", "text": "Hi"}]} for cid in call_ids]
    (data_dir / "transcripts_dev.jsonl").write_text("\n".join(json.dumps(r) for r in records))

def _prompts_dir(tmp_path):
    p = tmp_path / "prompts"
    p.mkdir()
    (p / "v1.txt").write_text("Determine the 4 signals.")
    return p

def test_run_analyzes_all_new_calls(tmp_path):
    _write_dataset(tmp_path, ["dev_001", "dev_002", "dev_003"])
    prompts_dir = _prompts_dir(tmp_path)
    conn = init_db(tmp_path / "t.db")
    client = make_fake_client(make_call_analysis())
    summary = run("dev", "v1", conn, client, "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    assert summary == {"analyzed": 3, "skipped": 0, "failed": []}
    assert all(has_all_signals_saved(conn, cid, "v1") for cid in ("dev_001", "dev_002", "dev_003"))

def test_run_skips_already_saved_calls(tmp_path):
    _write_dataset(tmp_path, ["dev_001", "dev_002", "dev_003"])
    prompts_dir = _prompts_dir(tmp_path)
    conn = init_db(tmp_path / "t.db")
    run("dev", "v1", conn, make_fake_client(make_call_analysis()), "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    second_client = make_fake_client(make_call_analysis())
    summary = run("dev", "v1", conn, second_client, "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    assert summary == {"analyzed": 0, "skipped": 3, "failed": []}
    assert second_client.last_kwargs is None

def test_run_counts_failed_without_saving(tmp_path):
    _write_dataset(tmp_path, ["dev_001", "dev_002"])
    prompts_dir = _prompts_dir(tmp_path)
    conn = init_db(tmp_path / "t.db")
    client = make_fake_client(RuntimeError("api down"))
    summary = run("dev", "v1", conn, client, "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    assert summary["analyzed"] == 0
    assert summary["skipped"] == 0
    assert {f["call_id"] for f in summary["failed"]} == {"dev_001", "dev_002"}
    assert all("api down" in f["error"] for f in summary["failed"])
    assert not has_all_signals_saved(conn, "dev_001", "v1")

def test_run_handles_missing_prompt_version_as_failure(tmp_path):
    _write_dataset(tmp_path, ["dev_001"])
    prompts_dir = _prompts_dir(tmp_path)  # only v1.txt exists
    conn = init_db(tmp_path / "t.db")
    client = make_fake_client(make_call_analysis())
    summary = run("dev", "v2", conn, client, "gpt-4o-mini", prompts_dir, base_dir=tmp_path)
    assert summary["analyzed"] == 0
    assert len(summary["failed"]) == 1
    assert summary["failed"][0]["call_id"] == "dev_001"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_run_analysis.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.run_analysis'`)

- [ ] **Step 3: Implement `run(...)` and `main(...)` in `scripts/run_analysis.py`**

```python
from app.analysis import analyze
from app.data_io import load_transcripts
from app.db import has_all_signals_saved, save_analysis

def run(dataset, prompt_version, conn, client, model, prompts_dir, base_dir="."):
    transcripts = load_transcripts(dataset, base_dir=base_dir)
    analyzed = skipped = 0
    failed = []
    for call_id, record in transcripts.items():
        if has_all_signals_saved(conn, call_id, prompt_version):
            skipped += 1
            continue
        try:
            result = analyze(record["turns"], prompt_version, client, model, prompts_dir=prompts_dir)
        except Exception as exc:
            failed.append({"call_id": call_id, "error": str(exc)})
            continue
        save_analysis(conn, call_id, prompt_version, result)
        analyzed += 1
    return {"analyzed": analyzed, "skipped": skipped, "failed": failed}
```

`main(argv=None)` calls `load_dotenv()` (from `python-dotenv`) first, before anything else — `get_settings()` itself no longer loads `.env` (Global Constraints). Then it builds an `argparse.ArgumentParser` with `--dataset` (`choices=["dev", "test"]`, required) and `--prompt-version` (required), loads `get_settings()`, opens `init_db(settings.db_path)`, builds `get_openai_client()`, calls `run(...)` with `settings.openai_model`, `settings.prompts_dir`, `settings.base_dir`, and prints the summary (analyzed/skipped counts, then each failed `call_id` and error on its own line).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_run_analysis.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add scripts/__init__.py scripts/run_analysis.py tests/test_run_analysis.py
git commit -m "feat: add batch analysis CLI runner"
```

---

### Task 10: Scoring

**Files:**
- Create: `tests/conftest.py` (pytest fixture `scoring_fixture`, distinct from `tests/helpers.py`'s plain functions)
- Create: `app/scoring.py`
- Test: `tests/test_scoring.py`

**Interfaces:**
- Consumes: `load_labels` (Task 4); `get_predictions_for_dataset` (Task 8); `SIGNAL_NAMES` (Task 2); `init_db`, `save_analysis` (Task 8, for the fixture); `make_call_analysis` (`tests/helpers.py`, Task 6).
- Produces: `evaluate(dataset: str, prompt_version: str, conn, base_dir: str = ".") -> dict` with shape `{"signals": {signal: {"precision": float, "recall": float, "f1": float, "evidence_accuracy": float}}, "misses": [{"call_id", "signal", "predicted", "actual", "evidence_lines", "reason"}], "unscored_count": int}`. Also, in `tests/conftest.py`: a `scoring_fixture(tmp_path)` pytest fixture returning `{"base_dir": tmp_path, "conn": conn}` for a fixed 4-call dev dataset (see Step 1), reused by Task 11.

- [ ] **Step 1: Create `tests/conftest.py` with `scoring_fixture`**

```python
# tests/conftest.py
import json
import pytest
from app.db import init_db, save_analysis
from tests.helpers import make_call_analysis

@pytest.fixture
def scoring_fixture(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    turns = [{"speaker": "agent", "text": "Hi"}, {"speaker": "caller", "text": "..."}]
    transcripts = [
        {"call_id": cid, "business_type": "x", "business_name": "x", "turns": turns}
        for cid in ("dev_001", "dev_002", "dev_003", "dev_004")
    ]
    (data_dir / "transcripts_dev.jsonl").write_text("\n".join(json.dumps(r) for r in transcripts))
    labels = [
        {"call_id": "dev_001", "signals": {"appointment_booked": True, "purchase_made": False, "complaint": False, "cancellation_request": False},
         "evidence_turns": {"appointment_booked": [1], "purchase_made": [], "complaint": [], "cancellation_request": []}},
        {"call_id": "dev_002", "signals": {"appointment_booked": False, "purchase_made": False, "complaint": False, "cancellation_request": False},
         "evidence_turns": {"appointment_booked": [], "purchase_made": [], "complaint": [], "cancellation_request": []}},
        {"call_id": "dev_003", "signals": {"appointment_booked": False, "purchase_made": False, "complaint": True, "cancellation_request": False},
         "evidence_turns": {"appointment_booked": [], "purchase_made": [], "complaint": [1], "cancellation_request": []}},
        {"call_id": "dev_004", "signals": {"appointment_booked": False, "purchase_made": False, "complaint": False, "cancellation_request": False},
         "evidence_turns": {"appointment_booked": [], "purchase_made": [], "complaint": [], "cancellation_request": []}},
    ]
    (data_dir / "labels_dev.jsonl").write_text("\n".join(json.dumps(r) for r in labels))

    conn = init_db(tmp_path / "t.db")
    save_analysis(conn, "dev_001", "v1", make_call_analysis(
        appointment_booked={"value": True, "evidence_lines": [1], "reason": "caller confirmed a time"}))
    save_analysis(conn, "dev_002", "v1", make_call_analysis(
        purchase_made={"value": True, "evidence_lines": [0], "reason": "caller agreed to pay"}))
    save_analysis(conn, "dev_003", "v1", make_call_analysis(
        complaint={"value": True, "evidence_lines": [0], "reason": "caller sounded upset"}))
    # dev_004 intentionally left unanalyzed for "v1"
    return {"base_dir": tmp_path, "conn": conn}
```

- [ ] **Step 2: Write the failing test**

```python
# tests/test_scoring.py
from app.scoring import evaluate

def test_evaluate_computes_metrics_evidence_accuracy_misses_and_unscored(scoring_fixture):
    result = evaluate("dev", "v1", scoring_fixture["conn"], base_dir=scoring_fixture["base_dir"])

    assert result["unscored_count"] == 1
    assert result["signals"]["appointment_booked"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "evidence_accuracy": 1.0}
    assert result["signals"]["purchase_made"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "evidence_accuracy": 0.0}
    assert result["signals"]["complaint"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "evidence_accuracy": 0.0}
    assert result["signals"]["cancellation_request"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "evidence_accuracy": 0.0}
    assert result["misses"] == [
        {"call_id": "dev_002", "signal": "purchase_made", "predicted": True, "actual": False,
         "evidence_lines": [0], "reason": "caller agreed to pay"},
    ]
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_scoring.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.scoring'`)

- [ ] **Step 4: Implement `evaluate(...)` in `app/scoring.py`**

Algorithm: `labels = load_labels(dataset, base_dir)`; `call_ids = list(labels)`; `preds = get_predictions_for_dataset(conn, call_ids, prompt_version)`; a call counts as analyzed iff `(call_id, SIGNAL_NAMES[0])` is in `preds` (rows are all-or-nothing per call, so checking one signal suffices); `unscored_count = len(call_ids) - len(analyzed_call_ids)`. For each signal, walk the analyzed calls accumulating TP/FP/FN/TN against `labels[call_id]["signals"][signal]`; on a true positive, check whether `set(pred["evidence_lines"]) & set(labels[call_id]["evidence_turns"][signal])` is non-empty to accumulate evidence-accuracy's numerator/denominator; on any mismatch, append a miss record built from `preds[(call_id, signal)]`. `precision = tp / (tp + fp) if (tp + fp) else 0.0`; `recall = tp / (tp + fn) if (tp + fn) else 0.0`; `f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0`; `evidence_accuracy = hits / total if total else 0.0`.

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_scoring.py -v`
Expected: PASS (1 passed)

- [ ] **Step 6: Commit**

```bash
git add app/scoring.py tests/conftest.py tests/test_scoring.py
git commit -m "feat: add precision/recall/F1/evidence-accuracy scoring"
```

---

### Task 11: FastAPI app

**Files:**
- Create: `app/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `analyze` (Task 7); `init_db`, `get_predictions_for_call` (Task 8); `evaluate` (Task 10); `get_openai_client` (Task 6); `get_settings`, `Settings` (Task 1); `scoring_fixture` (`tests/conftest.py`, Task 10); `make_call_analysis`, `make_fake_client` (`tests/helpers.py`, Task 6).
- Produces: FastAPI `app` object with `POST /analyze`, `GET /calls/{call_id}`, `GET /eval` (`dataset` restricted to `Literal["dev", "test"]` — an invalid value 422s via FastAPI's own query validation, never reaching `evaluate()`), plus overridable dependencies `get_client`, `get_db_connection`, `get_app_settings`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_api.py
from fastapi.testclient import TestClient
from app.api import app, get_client, get_db_connection, get_app_settings
from app.config import Settings
from app.db import init_db, save_analysis
from tests.helpers import make_call_analysis, make_fake_client

def _settings(tmp_path):
    return Settings(openai_api_key="sk-test", openai_model="gpt-4o-mini",
                     db_path=str(tmp_path / "unused.db"), prompts_dir=str(tmp_path), base_dir=str(tmp_path))

def test_analyze_endpoint_returns_result(tmp_path):
    (tmp_path / "v1.txt").write_text("Determine the 4 signals.")
    expected = make_call_analysis(appointment_booked={"value": True, "evidence_lines": [0], "reason": "booked"})
    app.dependency_overrides[get_client] = lambda: make_fake_client(expected)
    app.dependency_overrides[get_app_settings] = lambda: _settings(tmp_path)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent", "text": "Hi"}],
        "prompt_version": "v1",
    })
    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["appointment_booked"]["value"] is True

def test_analyze_endpoint_rejects_invalid_body_without_calling_client(tmp_path):
    spy = make_fake_client(make_call_analysis())
    app.dependency_overrides[get_client] = lambda: spy
    app.dependency_overrides[get_app_settings] = lambda: _settings(tmp_path)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent"}],  # missing "text"
        "prompt_version": "v1",
    })
    app.dependency_overrides.clear()
    assert response.status_code == 422
    assert spy.last_kwargs is None

def test_calls_endpoint_aggregates_across_prompt_versions(tmp_path):
    conn = init_db(tmp_path / "t.db")
    save_analysis(conn, "dev_001", "v1", make_call_analysis())
    save_analysis(conn, "dev_001", "v2", make_call_analysis())
    app.dependency_overrides[get_db_connection] = lambda: conn
    client = TestClient(app)
    response = client.get("/calls/dev_001")
    app.dependency_overrides.clear()
    assert response.status_code == 200
    versions = {row["prompt_version"] for row in response.json()}
    assert versions == {"v1", "v2"}
    assert len(response.json()) == 8

def test_calls_endpoint_404_when_not_found(tmp_path):
    conn = init_db(tmp_path / "t.db")
    app.dependency_overrides[get_db_connection] = lambda: conn
    client = TestClient(app)
    response = client.get("/calls/unknown_001")
    app.dependency_overrides.clear()
    assert response.status_code == 404

def test_eval_endpoint_returns_scoring_result(scoring_fixture):
    app.dependency_overrides[get_db_connection] = lambda: scoring_fixture["conn"]
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        openai_api_key="sk-test", openai_model="gpt-4o-mini",
        db_path="unused.db", prompts_dir="unused", base_dir=str(scoring_fixture["base_dir"]))
    client = TestClient(app)
    response = client.get("/eval", params={"dataset": "dev", "prompt_version": "v1"})
    app.dependency_overrides.clear()
    assert response.status_code == 200
    body = response.json()
    assert body["unscored_count"] == 1
    assert body["signals"]["appointment_booked"]["precision"] == 1.0

def test_eval_endpoint_rejects_invalid_dataset(scoring_fixture):
    app.dependency_overrides[get_db_connection] = lambda: scoring_fixture["conn"]
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        openai_api_key="sk-test", openai_model="gpt-4o-mini",
        db_path="unused.db", prompts_dir="unused", base_dir=str(scoring_fixture["base_dir"]))
    client = TestClient(app)
    response = client.get("/eval", params={"dataset": "bogus", "prompt_version": "v1"})
    app.dependency_overrides.clear()
    assert response.status_code == 422

def test_analyze_endpoint_returns_422_for_missing_prompt_version(tmp_path):
    # no v1.txt written under tmp_path, so load_prompt_text raises FileNotFoundError
    app.dependency_overrides[get_client] = lambda: make_fake_client(make_call_analysis())
    app.dependency_overrides[get_app_settings] = lambda: _settings(tmp_path)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent", "text": "Hi"}],
        "prompt_version": "missing_version",
    })
    app.dependency_overrides.clear()
    assert response.status_code == 422

def test_analyze_endpoint_returns_502_for_model_side_failure(tmp_path):
    (tmp_path / "v1.txt").write_text("Determine the 4 signals.")
    app.dependency_overrides[get_client] = lambda: make_fake_client(RuntimeError("api down"))
    app.dependency_overrides[get_app_settings] = lambda: _settings(tmp_path)
    client = TestClient(app)
    response = client.post("/analyze", json={
        "turns": [{"speaker": "agent", "text": "Hi"}],
        "prompt_version": "v1",
    })
    app.dependency_overrides.clear()
    assert response.status_code == 502
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_api.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.api'`)

- [ ] **Step 3: Implement `app/api.py`**

```python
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
    return get_openai_client()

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
```

Notes:
- `get_db_connection` is a generator dependency: it opens a fresh connection via `init_db`, `yield`s it to the request handler, and closes it in a `finally` block once the request finishes — this is the resolution to a connection-leak issue found after Task 8 (every un-overridden real request now closes its own connection; no connection outlives its request). FastAPI recognizes a generator function passed to `Depends` and runs the code after `yield` as teardown automatically, whether the handler returns normally or raises.
- This supersedes an earlier module-level-singleton version of this function that existed only in planning — never implemented — which cached one connection for the whole process. That version does not need `check_same_thread=False` to be *safe* in the sense of avoiding the leak, but each request here does get its own connection in whatever thread handles it, so no connection object is ever touched by more than one thread at a time. `check_same_thread=False` is retained on `init_db` (from Task 8) regardless — it's a harmless default now rather than a load-bearing requirement for this endpoint's design, since there is no longer a cross-request shared connection.
- `get_db_connection` depends on `get_app_settings()` directly (not via `Depends`) so overriding `get_db_connection` alone (as the `/calls` tests do) is sufficient without also overriding settings.
- A test that sets `app.dependency_overrides[get_db_connection] = lambda: conn` (a plain function, not a generator) fully replaces the dependency — FastAPI does not run `get_db_connection`'s own open/close logic at all in that case, so the test's own `conn` is never closed by the app and remains open for the test's own assertions afterward.
- `dataset: Literal["dev", "test"]` makes FastAPI validate the query parameter itself — a value outside that set 422s before `get_eval`'s body (and therefore `evaluate()`) ever runs.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_api.py -v`
Expected: PASS (8 passed)

- [ ] **Step 5: Commit**

```bash
git add app/api.py tests/test_api.py
git commit -m "feat: add FastAPI endpoints for analyze, calls, and eval"
```

---

### Task 12: Final verification & usage docs

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: the whole `app`/`scripts` package built in Tasks 1-11.
- Produces: nothing new to import; this task verifies the integrated whole and documents how to run it.

- [ ] **Step 1: Run the full test suite**

Run: `pytest -v`
Expected: all tests pass (every test file from Tasks 1-11, no failures)

- [ ] **Step 2: Write `README.md`**

Cover: `pip install -r requirements.txt`; set `OPENAI_API_KEY` in `.env`; **write `prompts/v1.txt` yourself** before running anything live (not provided — this is the user's own prompt content per the design); batch usage (`python -m scripts.run_analysis --dataset dev --prompt-version v1`); starting the API (`uvicorn app.api:app --reload`); the 3 endpoints and what each expects/returns.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add usage instructions for the call signals pipeline"
```
