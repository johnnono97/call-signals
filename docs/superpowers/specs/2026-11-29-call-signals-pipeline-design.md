# Call Signals Pipeline — Design

## Intent

Build the pipeline described in CLAUDE.md: for each customer call transcript in
`data/`, ask an LLM whether the caller booked an appointment, made a purchase,
complained, or asked to cancel — each answer backed by the transcript line
that proves it and a one-sentence reason. Validate every reply, persist valid
answers, and score them against the labeled correct answers with
precision/recall/F1 and an evidence-accuracy check, per signal. Expose the
pipeline over a small FastAPI app.

The point of the project is to see how well a given prompt actually performs,
and to make it cheap to try a new prompt version and re-score without
re-touching calls already analyzed under a version.

## Goals

- Analyze any call from `transcripts_dev.jsonl` / `transcripts_test.jsonl`,
  getting back a validated true/false + evidence line(s) + reason for each of
  the 4 signals.
- Persist one row per (call, signal, prompt_version) in SQLite; never
  re-call OpenAI for a (call, prompt_version) pair already fully saved.
- Score saved predictions against the label files: precision, recall, F1 per
  signal; evidence accuracy per signal (among true positives, did at least
  one cited line match a labeled evidence line); the list of misses.
- Let prompt text live in versioned files under `prompts/`, written by hand,
  with no transcript-rendering logic baked into them.
- `POST /analyze` (ad-hoc, any transcript, not persisted), `GET /calls/{call_id}`
  (saved results), `GET /eval` (scoring) over this pipeline.

## Non-goals / anti-goals

- Scorecard (`scorecard_criteria.json`, the 5 agent-behavior checks) — out of
  scope, confirmed with the user.
- No retry logic anywhere — not for OpenAI API errors, not for validation
  failures. A failure is caught, logged (`call_id` + error), nothing is
  saved for that call, and it's counted. Silently retrying would hide how
  often a given prompt actually fails.
- No frontend (per CLAUDE.md).
- Not scoring evidence-line correctness for false predictions or false
  negatives — evidence accuracy is only defined (per the user) for true
  positives.
- Never edit the label files; never put the API key in code; tests never
  call the real OpenAI API — all hard constraints from CLAUDE.md.

## Constraints

- Python, OpenAI API, Pydantic, SQLite, FastAPI, pytest (per CLAUDE.md).
- `OPENAI_API_KEY` read from `.env`, never hardcoded.
- `pytest` must be run (and its output shown) before any task is declared
  done.
- Build only what's in this approved design; anything else gets asked about
  first.

## Approach considered

**How strictly to constrain OpenAI's output shape.** Two real options:

1. Pure prompt-engineering: the prompt text alone instructs JSON output;
   parse with `json.loads` + Pydantic; most faithful to "prompts I write
   myself" but more malformed-JSON failures in practice.
2. Same hand-written prompt text, but also pass OpenAI's structured-output
   schema (generated from the Pydantic response model) via
   `client.beta.chat.completions.parse(..., response_format=CallAnalysis)`.
   This guarantees syntactically/structurally valid JSON every time; the
   user's prompt text still controls all the instructional wording. Pydantic
   and a separate line-number-range check (next section) still catch bad
   *content* — just not bad *shape*, since that's now enforced by the API
   itself.

**Chosen: option 2.** Fewer wasted calls, same authorial control over prompt
content. Decided with the user.

**`prompt_version` immutability.** The skip-if-already-saved logic only
makes sense if a given `prompt_version` always means the same prompt text.
Asked the user: no hash-guard — pure convention, the user won't edit a
prompt file after calls have been analyzed under its version name. Bump the
filename (`v2.txt`) instead. No extra schema column for this.

## Design

### Two entry points, two behaviors

- **Batch path** (CLI runner, over `data/transcripts_{dev,test}.jsonl`):
  analyzes, validates, and *persists* to SQLite — this is what `/eval` and
  `GET /calls/{call_id}` read from.
- **Live path** (`POST /analyze`): takes an arbitrary transcript handed in
  the request body (not necessarily one of the labeled calls) plus a
  `prompt_version`, runs the same analysis + validation, and returns the 4
  answers directly. Nothing is written to SQLite — there's no `call_id` to
  key a row on, and the point of this endpoint is ad-hoc one-off checks,
  not building up the scored dataset.

Both paths share the same core analysis function (prompt loading, transcript
rendering, OpenAI call, Pydantic + line-range validation) — only what
happens after a successful result (save vs. return) differs.

### Data flow (batch path)

```
transcript (jsonl) --> render numbered turns (0-based, matches evidence_turns)
                    --> prompt = prompts/{version}.txt (system) + numbered transcript (user)
                    --> OpenAI structured-output call --> CallAnalysis (Pydantic)
                    --> line-number-range check (needs len(turns), so done
                        as a second pass, not inside the bare schema)
                    --> on success: insert 4 rows (one per signal) in one
                        transaction into SQLite
                    --> on any failure (API error, schema mismatch, bad
                        line number): log {call_id, error}, save nothing,
                        count as failed
```

The live path (`POST /analyze`) runs the same steps up through validation,
then returns the result (or an error) instead of touching SQLite — there's
no `call_id` and nothing is skipped or cached.

Validation is explicitly two-step, matching the user's wording ("Pydantic
plus a check that line numbers exist"): the Pydantic model enforces shape
(booleans present, `evidence_lines` is a list of ints, `reason` is a
non-empty string); a separate function checks every cited index is within
`range(len(turns))` for that specific call, since the bare schema has no way
to know how long the transcript was.

### Response schema (`app/models.py`)

```python
class SignalResult(BaseModel):
    value: bool
    evidence_lines: list[int]   # 0-based indices into turns; may be empty if value is False
    reason: str                 # one sentence

class CallAnalysis(BaseModel):
    appointment_booked: SignalResult
    purchase_made: SignalResult
    complaint: SignalResult
    cancellation_request: SignalResult
```

A validator requires `reason` to be non-empty and, when `value` is True,
requires `evidence_lines` to be non-empty. The in-range check against the
actual transcript length runs afterward, outside the schema. (A `False`
value with non-empty `evidence_lines` is accepted, not rejected — harmless
and not worth failing a call over.)

### Prompts (`prompts/`)

- `prompts/v1.txt` etc. — plain text, hand-written: signal definitions,
  what counts as proof, output expectations, in the user's own words.
- `prompt_version` = filename stem (`"v1"` from `prompts/v1.txt`).
- Code always appends the numbered transcript as a separate user-message
  section (`"{i}: {speaker}: {text}"` per line, 0-based) — this part is not
  something the user retypes per prompt version.

### SQLite (`app/db.py`)

Single table:

```sql
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY,
    call_id TEXT NOT NULL,
    signal TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    value INTEGER NOT NULL,         -- 0/1
    evidence_lines TEXT NOT NULL,   -- JSON-encoded list[int]
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(call_id, signal, prompt_version)
);
```

One row per (call, signal, prompt_version) — 4 rows per successfully
analyzed call. Before calling OpenAI for a (call_id, prompt_version), check
whether all 4 rows already exist; if so, skip the call entirely (no API
call). Since the 4 rows for a call are inserted in a single transaction only
on full success, partial rows for a call shouldn't occur.

### Batch runner (`scripts/run_analysis.py`)

Not explicitly requested, but required to populate the DB in bulk (eval
reads from the DB, not live from OpenAI). CLI: `--dataset {dev,test}
--prompt-version vN`. Iterates that dataset's transcripts, skips
already-saved calls, analyzes the rest, and prints a summary: analyzed /
skipped / failed, plus the failed `call_id`s and their errors.

### Scoring (`app/scoring.py`)

`evaluate(dataset, prompt_version)`:

- Loads the matching label file and the saved predictions for that
  `prompt_version` whose `call_id`s belong to that dataset.
- Calls with no saved prediction (never run, or failed validation) are
  excluded from scoring and reported as `unscored_count` — eval has no way
  to distinguish "never run" from "failed," since failures aren't persisted
  (that distinction only exists in the batch runner's own output).
- Per signal: TP/FP/FN/TN against the label's boolean, then precision,
  recall, F1 (0 if a denominator is 0).
- Misses: every `{call_id, signal, predicted, actual, evidence_lines, reason}`
  where `predicted != actual` — the saved `evidence_lines` and `reason` are
  included so a miss can be diagnosed from the eval output alone, without a
  DB query.
- Evidence accuracy per signal: among true positives only, the fraction
  where `set(evidence_lines) & set(label_evidence_turns[signal])` is
  non-empty. Both sides are 0-based turn indices, so no conversion needed.

### FastAPI (`app/api.py`)

- `POST /analyze` — body `{turns: [{speaker, text}, ...], prompt_version}`.
  Runs the analysis live against the given transcript and returns the 4
  signal answers (or an error if validation fails). Nothing is saved — see
  "Two entry points" above.
- `GET /calls/{call_id}` — all saved rows for that call across every
  `prompt_version` tried so far (from the batch path only). 404 if nothing
  saved.
- `GET /eval?dataset=dev|test&prompt_version=v1` — the `evaluate(...)`
  result as JSON: per-signal precision/recall/F1/evidence accuracy, misses,
  `unscored_count`.

### Config

- `OPENAI_API_KEY` from `.env` (via `python-dotenv` or plain `os.environ`).
- Model name from an env var with a default (e.g. `OPENAI_MODEL`, default
  `gpt-4o-mini`), never hardcoded as the only option.
- DB path defaults to the already-gitignored `calls_db.db`.

### Testing

- Tests never call the real API: the OpenAI client is mocked/injected so
  `app/llm.py`'s call site is swappable in tests.
- A temp SQLite DB per test (via `tmp_path`), never the real `calls_db.db`.
- Coverage, as two separate concerns since the line-range check is its own
  function, not part of the Pydantic model:
  - Pydantic (shape only): accepts a well-formed response; rejects empty
    `reason`; rejects empty `evidence_lines` when `value` is True.
  - Range-check function (content, needs `len(turns)`): accepts in-range
    indices; rejects an out-of-range index (`>= len(turns)`); rejects a
    negative index.
  - DB insert-and-skip-if-already-saved logic.
  - precision/recall/F1 and evidence accuracy against small hand-built
    fixtures.
  - The 3 FastAPI endpoints via `TestClient` with the OpenAI call mocked
    and DB path overridden.

## Left to the builder

- Exact module layout (proposed): `app/{models,data_io,llm,db,scoring,api}.py`,
  `scripts/run_analysis.py`, `prompts/v1.txt`, `tests/test_*.py`,
  `requirements.txt`, `conftest.py` fixtures for the temp DB and fake
  transcripts/labels.
- Exact log format for failed calls in the batch runner (stdout is fine;
  no requirement to persist failures).
- Exact wording of `prompts/v1.txt` — the user writes this themselves.
