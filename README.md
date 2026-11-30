# Call Signals Pipeline

A Python program that reads customer phone-call transcripts, uses an LLM to detect whether the caller booked an appointment, made a purchase, complained, or asked to cancel, and measures accuracy against labeled correct answers.

## Setup

### 1. Install Dependencies

Create and activate a virtual environment first, so this project's pinned
dependency versions don't collide with (or get installed into) anything else
on your machine:

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows (Git Bash)
source .venv/Scripts/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

Then, with the venv active:

```bash
pip install -r requirements.txt
```

### 2. Set Your OpenAI API Key

Create a `.env` file in the project root:

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
OPENAI_API_KEY=sk-...
```

Alternatively, set the environment variable directly:

```bash
export OPENAI_API_KEY=sk-...
```

### 3. Create Your Prompt

Before running any analysis, you must write your own prompt template. This is the core logic that tells the LLM how to detect signals in a transcript.

Create `prompts/v1.txt` with your analysis prompt. The prompt will receive:
- A numbered transcript where each line is `[speaker]: [text]`
- Instructions to detect four signals: `appointment_booked`, `purchase_made`, `complaint`, `cancellation_request`

Each signal must include:
- `value`: boolean (true/false)
- `evidence_lines`: list of transcript line numbers (empty list if false, non-empty if true)
- `reason`: string explaining the detection

Example prompt structure (you must write your own):

```
You are analyzing a customer support call transcript.
For each signal below, determine if it occurred in the transcript.
Return a JSON object with appointment_booked, purchase_made, complaint, and cancellation_request,
each with value (boolean), evidence_lines (list of line indices), and reason (string explanation).
```

## Batch Analysis

Analyze all transcripts in a dataset using the CLI:

```bash
python -m scripts.run_analysis --dataset dev --prompt-version v1
```

Arguments:
- `--dataset`: Choose `dev` or `test` (data is loaded from `data/` directory)
- `--prompt-version`: Name of your prompt file in `prompts/` (e.g., `v1` loads `prompts/v1.txt`)

Output:
```
analyzed: 42, skipped: 5
call_id_123: [Errno 2] No such file or directory: 'prompts/v2.txt'
...
```

The first line is the summary (`analyzed: <n>, skipped: <n>`). Any failed calls are
then printed one per line as `{call_id}: {error}` — the error text is whatever
`str(exc)` produces for the exception that failed that call (a missing prompt
file, an OpenAI error, a model response that failed validation, etc.).

The CLI:
- Loads transcripts from `data/transcripts_{dataset}.jsonl`
- Calls OpenAI for each transcript using your prompt
- Saves results to SQLite database (`calls_db.db` by default)
- Skips calls already analyzed with that prompt version
- Reports counts: analyzed, skipped, and any failures (logged and skipped, not retried)

## API Server

Start the FastAPI server:

```bash
uvicorn app.api:app --reload
```

The server listens on `http://localhost:8000` by default.

### Endpoints

#### `POST /analyze`

Analyze a single transcript without saving to the database.

**Request:**
```json
{
  "turns": [
    {"speaker": "Agent", "text": "Hello, how can I help you today?"},
    {"speaker": "Customer", "text": "I'd like to book an appointment"}
  ],
  "prompt_version": "v1"
}
```

**Response (200 OK):**
```json
{
  "appointment_booked": {
    "value": true,
    "evidence_lines": [1],
    "reason": "Customer explicitly stated intent to book an appointment"
  },
  "purchase_made": {
    "value": false,
    "evidence_lines": [],
    "reason": "No purchase mentioned"
  },
  "complaint": {
    "value": false,
    "evidence_lines": [],
    "reason": "No complaint detected"
  },
  "cancellation_request": {
    "value": false,
    "evidence_lines": [],
    "reason": "No cancellation request"
  }
}
```

**Error Responses:**
- `422`: Prompt version not found
- `502`: OpenAI API error or model failure
- `503`: `OPENAI_API_KEY` is not set

---

#### `GET /calls/{call_id}`

Retrieve all saved predictions for a specific call across all prompt versions.

**Request:**
```
GET /calls/call_12345
```

**Response (200 OK):**
Array of prediction rows, one per signal per prompt version:
```json
[
  {
    "call_id": "call_12345",
    "prompt_version": "v1",
    "signal": "appointment_booked",
    "value": true,
    "evidence_lines": [1, 5],
    "reason": "Customer explicitly stated intent to book",
    "created_at": "2024-11-29T18:30:45.123456+00:00"
  },
  ...
]
```

**Error Responses:**
- `404`: Call not found in database

---

#### `GET /eval`

Evaluate model accuracy against labeled test/dev data.

**Request:**
```
GET /eval?dataset=dev&prompt_version=v1
```

**Query Parameters:**
- `dataset`: `dev` or `test` (must match the data used for batch analysis)
- `prompt_version`: Name of the prompt used for analysis

**Response (200 OK):**
Scoring metrics per signal with misses list:
```json
{
  "signals": {
    "appointment_booked": {
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0,
      "evidence_accuracy": 1.0
    },
    "purchase_made": {
      "precision": 0.0,
      "recall": 0.0,
      "f1": 0.0,
      "evidence_accuracy": 0.0
    },
    "complaint": {
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0,
      "evidence_accuracy": 0.0
    },
    "cancellation_request": {
      "precision": 0.0,
      "recall": 0.0,
      "f1": 0.0,
      "evidence_accuracy": 0.0
    }
  },
  "misses": [
    {
      "call_id": "dev_002",
      "signal": "purchase_made",
      "predicted": true,
      "actual": false,
      "evidence_lines": [0],
      "reason": "caller agreed to pay"
    }
  ],
  "unscored_count": 1
}
```

Field definitions:
- `signals`: Per-signal metrics object containing:
  - `precision`: True positives / (true positives + false positives)
  - `recall`: True positives / (true positives + false negatives)
  - `f1`: Harmonic mean of precision and recall
  - `evidence_accuracy`: Fraction of true positive predictions where evidence lines overlapped with labeled evidence
- `misses`: Array of predictions that did not match labels (predicted != actual)
- `unscored_count`: Number of labeled calls with no saved prediction for this prompt_version (not yet analyzed, or analysis failed during batch run)

**Error Responses:**
- `422`: Invalid `dataset` (must be `dev` or `test`)

`prompt_version` is not validated against anything — there is no way to know in
advance whether a given name was ever actually analyzed. An unrecognized
`prompt_version` (e.g. a typo, or one that was never run) returns `200` with
every signal's metrics at `0.0` and `unscored_count` equal to the full size of
the dataset, since no predictions exist under that name. This is intentional:
`/eval` cannot distinguish "never analyzed" from "analysis failed for every
call" from "wrong prompt_version" — all three look identical from the
database's point of view.

---

## Configuration

Optional environment variables (defaults shown):

```bash
# LLM settings
OPENAI_MODEL=gpt-4o-mini    # OpenAI model to use
OPENAI_API_KEY=sk-...        # Required; your OpenAI API key

# Paths
DB_PATH=calls_db.db          # SQLite database file
PROMPTS_DIR=prompts          # Directory containing prompt files
BASE_DIR=.                   # Base directory for data/ and prompts/ lookup
```

## Data Format

See `data/README.md` for the full dataset description. Summary:

### Transcripts (`data/transcripts_dev.jsonl`, `data/transcripts_test.jsonl`)

Each line is a JSON object:
```json
{
  "call_id": "dev_001",
  "business_type": "dental_clinic",
  "business_name": "Harbor Family Dentistry",
  "turns": [
    {"speaker": "agent", "text": "Hello"},
    {"speaker": "caller", "text": "Hi there"}
  ]
}
```

### Labels (`data/labels_dev.jsonl`, `data/labels_test.jsonl`)

Each line is a JSON object with ground truth. `signals` holds the boolean
answer for each of the 4 signals; `evidence_turns` holds the 0-based turn
indices that prove each signal (empty when the signal is false); `scorecard`
holds separate, unrelated call-quality checks (not scored by `/eval`):
```json
{
  "call_id": "dev_001",
  "signals": {
    "appointment_booked": false,
    "purchase_made": false,
    "complaint": false,
    "cancellation_request": false
  },
  "evidence_turns": {
    "appointment_booked": [],
    "purchase_made": [],
    "complaint": [],
    "cancellation_request": []
  },
  "scorecard": {
    "greeted_with_business_name": true,
    "asked_caller_name": true,
    "confirmed_contact_info": false,
    "offered_next_step": true,
    "thanked_caller": true
  }
}
```

Never edit these label files — they are ground truth.

## Running Tests

Verify the system works:

```bash
pytest -v
```

All tests use mocks; they never call the real OpenAI API.


## Results

Three prompt versions, scored on 60 labeled dev calls. The best version was then
run once on 30 held-out test calls it never saw during tuning.

| | v1 (dev) | v2 (dev) | v3 (dev) | v3 (test, final) |
|---|---|---|---|---|
| False alarms | 19 | 5 | 0 | 0 |
| Lowest precision | 0.63 | 0.77 | 1.00 | 1.00 |
| Recall (all signals) | 1.0 | 1.0 | 1.0 | 1.0 |

**What each version fixed**
- **v1 → v2:** added the signal definitions. Fixed reschedules being read as
  cancellations, and past visits and callbacks being read as bookings.
  Booking evidence accuracy rose from 0.74 to 1.00, because the model started
  citing the caller's commitment line.
- **v2 → v3:** added two complaint rules, written from v2's actual misses:
  a reason for canceling ("too expensive") is not a complaint, and asking to
  understand a bill is a neutral question.

**What I caught along the way**
- The pipeline didn't set `temperature=0`, so results varied between runs.
  Fixed before comparing prompt versions.
- The OpenAI SDK silently retries failed calls by default, which broke my
  no-retry rule. Set `max_retries=0`.
- Full log of agent mistakes caught in review: see NOTES.md.

**Limitation:** the dataset is synthetic, and its trick cases follow patterns,
which helps explain the perfect scores. The next step would be testing on
real call transcripts.

## How it was built

Agent-first with Claude Code and the Superpowers plugin: a design doc I
approved, a 12-task plan, a failing test written before each piece of code,
code review after every task, and a final whole-branch review. Design and
plan are in `docs/superpowers/`.
