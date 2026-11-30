# Call Signals & Scorecard dataset (synthetic)

90 synthetic customer phone-call transcripts for 5 kinds of local businesses
(dental clinic, auto repair, HVAC, insurance agency, solar installer).

| File | What it is |
| --- | --- |
| transcripts_dev.jsonl | 60 calls you develop and tune prompts on |
| labels_dev.jsonl | Correct answers for the 60 dev calls |
| transcripts_test.jsonl | 30 calls held out for the final score. Do not tune on these. |
| labels_test.jsonl | Correct answers for the 30 test calls |
| signal_definitions.json | Plain-English definition of each of the 4 signals |
| scorecard_criteria.json | Plain-English definition of each of the 5 scorecard items |

## Transcript record (one JSON object per line)
{"call_id": "dev_001", "business_type": "dental_clinic", "business_name": "Harbor Family Dentistry",
 "turns": [{"speaker": "agent", "text": "..."}, {"speaker": "caller", "text": "..."}]}

## Label record (one JSON object per line, same call_id)
{"call_id": "dev_001",
 "signals": {"appointment_booked": false, "purchase_made": false, "complaint": false, "cancellation_request": false},
 "evidence_turns": {"appointment_booked": [], ...},   # 0-based indexes into turns
 "scorecard": {"greeted_with_business_name": true, "asked_caller_name": true,
               "confirmed_contact_info": false, "offered_next_step": true, "thanked_caller": true}}

The data includes deliberate trick cases: asking about availability without booking,
mentioning a past appointment, "I'm not complaining", asking about the cancellation
policy without canceling, and rescheduling (counts as a booking, not a cancellation).
