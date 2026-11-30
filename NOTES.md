# Agent mistakes caught

- Design: agent offered "retry once" on failures. I never asked for retries;
  rule is log and skip. Caught reading the options. Rejected it.

- Design: POST /analyze took a call_id from the dataset, so it couldn't analyze
  a new call. Caught in design review. Changed it to take a transcript.

- Design: misses list left out the AI's reason and evidence lines, which I need
  to diagnose errors. Caught in design review. Added them.

- Plan: get_settings() reloaded .env every call, so two tests expecting no API key
  would fail on my machine. Caught in plan review. Load .env once at entry points.

- Plan: find_transcript() was planned but nothing used it. Caught in plan review.
  Removed (CLAUDE.md rule: build only what's in the plan).