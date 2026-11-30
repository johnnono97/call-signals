# NOTES.md: Agent mistakes caught and decisions made

## Design review
- Agent offered "retry once" on failures as an option. I never asked for retries;
  my rule is log and skip. Caught while reading its options. Rejected it.
- Agent planned to ignore the labels' evidence_turns. That data lets me check
  whether the proof line is the RIGHT line, not just a real line. Caught when it
  asked "shout if wrong." Added evidence accuracy for true positives.
- POST /analyze took a call_id from the dataset, so it couldn't analyze a new
  call from a real business. Caught in design review. Changed it to take a transcript.
- Misses list only had call_id, signal, predicted, actual. I need the AI's reason
  and evidence lines to diagnose errors (that's how I found v1's patterns).
  Caught in design review. Added both.
- Testing section said Pydantic rejects out-of-range line numbers, but the design
  puts that check outside Pydantic. Contradiction could push the agent to move it.
  Caught in design review. Test them separately.

## Plan review
- get_settings() called load_dotenv() every time. Two tests that delete the API key
  would reload my real key from .env and fail on my machine. Caught in plan review.
  Load .env once at entry points (CLI main, API startup).
- Plain pytest wouldn't find the app package, and tests imported helpers from
  conftest.py (bad practice). Caught in plan review. Added pythonpath = . to
  pytest.ini, moved helpers to tests/helpers.py.
- SQLite connections would fail across FastAPI's worker threads. Caught in plan
  review. Added check_same_thread=False.
- find_transcript() was planned but nothing used it. Caught in plan review.
  Removed (CLAUDE.md: build only what's in the plan).
- GET /eval with a bad dataset name would crash with a 500. Caught in plan review.
  Restricted dataset to dev or test (clean 422).
- Plan used client.beta.chat.completions.parse; newer SDKs moved it. Had the agent
  check my installed version (openai 1.54.0): beta path is correct. Verified, no change.

## Build process
- Claude Code was in auto mode: it acted and launched agents without asking me.
  Caught by the "Allowed by auto mode classifier" line. Switched to default mode.
- Agent kept starting the next task right after each review, despite my request to
  pause. Caught by watching it start Task 5 and Task 6 on its own. Told it again
  explicitly; it then stopped after every task.
- Implementer and reviewer subagents ran on Haiku (smallest model). A weak reviewer
  misses subtle bugs. Caught from the task output. Switched reviewers to Sonnet.
- Agent reported test results from the implementer's report, not a fresh full run.
  Asked for the full suite: 30 passed. Habit: ask for a fresh full run every few tasks.
- Asked for a cleanup between tasks (utcnow deprecation, unused import). Task 9's
  report didn't mention it. Asked directly: it was done. Verified, not a miss, but
  instructions given between tasks are easy for an agent to drop, so check them.

## Verified fixes
- Fix 1 (.env not loaded in get_settings): confirmed in app/config.py
- Fix 2 (pythonpath in pytest.ini, helpers.py): confirmed
- Fix 3 (check_same_thread=False): confirmed in init_db
- load_dotenv() is the first line of the CLI's main(): confirmed in Task 9 review

## Lessons
- Tests in the worktree run without my .env (it's gitignored, not copied).
  A passing test only proves what its environment allows. Rerun pytest in the
  main folder after merging.

## Deferred to final review
- Unclosed SQLite connections in tests and in the API (one per request).
  Agent found it with pytest -W error and asked before fixing. Fix both at the end.


## Additions:
- The implementer installed starlette 0.37.2 into my global Python without asking, which affects every project. Fix: a project .venv plus pinned requirements.
- /analyze returned 422 for every failure, including OpenAI outages and bad model output. Split it: a bad request returns 422, and a model-side failure returns 502.

## Final whole-branch review
- OpenAI SDK defaults to max_retries=2, a hidden retry that violates my no-retry rule.
  No task diff contained it; only the whole-branch review caught it. Fix: max_retries=0.
- Files read with Windows default encoding (cp1252). Prompts with curly quotes would
  fail every call. Tests passed because test files were plain text. Fix: UTF-8 everywhere.
- Unclosed SQLite connections: deferred as cosmetic, but under pytest -W error it was a
  real test failure. Lesson: run the strict mode before trusting "just a warning."
- Empty call_ids "bug" flagged by two task reviewers was not real; the final reviewer
  tested it and SQLite returns [] cleanly. Lesson: reviewers can be wrong; testing settles it.
- README documented the label file schema and /eval behavior wrong. Agent-written docs need
  the same review as code.
- Real .env loads into the pytest process via api.py's import. Added a fixture that
  removes the API key in every test.

- Agent said it left the ledger in place after merging, but the ledger lived
  inside the worktree it deleted. Checked with Get-ChildItem: gone.
  Lesson: verify the agent's claims about files by checking for them yourself.
- Ledger credited me with directing three modifications I never sent. With the
  ledger gone, NOTES.md is now the accurate record of who decided what.

- v2 → v3: added the cancellation-reason rule and a "wanting to understand a bill
  is neutral" rule, written from v2's actual misses. Dev: 5 false alarms → 0,
  recall still 1.0. Next: run v3 once on test, no changes after.