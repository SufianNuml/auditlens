# Incident 05: a crash during a review left a run stuck forever

| | |
|---|---|
| **Found** | Phase 11 failure testing, Scenario 8 (the app crashes while a review is pending) |
| **Severity** | Medium: no wrong payment, but a stuck run and a risk of a double entry in an append-only audit log |
| **Status** | Fixed; one limit listed below |

## What happened

When the gate sends a run to a person, the run pauses. Its state is saved in a LangGraph
checkpoint database, and the run id is the thread id. A reviewer's decision then goes
through three steps:

```
human_review (takes the decision) -> record_review (writes review_log) -> persist (stores the invoice, closes the run)
```

I killed a real process (`os._exit`, no clean-up) at four points, restarted, and had a
second reviewer try to decide.

| Crash point | After the restart (before the fix) |
|---|---|
| before the decision is written | waiting again; the reviewer's click is lost, nothing else |
| **after the decision is written** | **stuck**: in the queue, 1 decision on record, invoice not stored, every new decision refused |
| **before the invoice is stored** | **stuck**, the same |
| after the invoice is stored | completed. Correct |

```
after restart: status=awaiting_review | review_log rows=1 | invoices=57 | in queue=True
second decision: ReviewNotPending run cc58b5b5-... has no paused investigation to resume
```

There was no button and no command to get out of this, only editing the database by hand.

## How it was detected

A failure test runs the real review tool in separate processes and kills one at each
step. It expected "finished once, one row in `review_log`", and got a run that never
finished.

## Root cause

1. **A state nobody handled.** Resume refused any run not paused at the review. That is
   right for a run decided twice, but a run *past* the review and not yet closed matched
   no case.
2. **A trap for the obvious fix.** LangGraph's default durability is `"async"`: the
   checkpoint is written in the background while the next step runs, so a crash can lose
   it. After a crash just *after* `record_review`, the checkpoint still said
   `next: record_review`. "Just replay the graph" would have written the decision **twice**
   into `review_log`. That log is append-only (database triggers refuse update and
   delete), so the extra row could never be removed.

## Fix

- **Checkpoints are written before the next step starts** (`durability="sync"` in
  `src/auditlens/agent/run.py`).
- **A decision is written once.** `record_review` writes nothing if the run already has a
  row in `review_log`.
- **Recovery** (`finish_recorded` in `agent/run.py`, `Pipeline.recover()`): a run whose
  checkpoint is past the review is finished with the decision on record, and nobody is
  asked again. It runs when the app starts and when the review tool lists the queue, and
  it is logged as `review_recovered`.
- **A second reviewer is told why**, with `ReviewAlreadyRecorded`, instead of a generic
  refusal.

After the fix, at all four crash points: one decision in `review_log`, the invoice stored
once, and nothing left in the queue.

```
after restart: status=awaiting_review | review_log rows=1 | invoices=57 | in queue=True
recover() at startup finished: 1 run(s)
after recovery: status=completed | review_log rows=1 | invoices=58 | in queue=False
```

**Found on the way:** LangGraph 1.3.5 crashes with `durability="sync"` on a graph with no
checkpointer (evaluation mode). The full test suite caught it at once (15 failures). The
option is now passed only when there is a checkpointer.

## Known limit

The app runs as one process. Two reviewers resuming the same run at the same instant in
two processes is not covered; that deployment would need a lock per run.

## What I would monitor in production

- Every `review_recovered` event: each one is a crash in the middle of a decision.
- Any run in `awaiting_review` for longer than one working day.

## Lesson

"Just retry" is only safe when every step can run twice without harm. Make writes
idempotent before relying on replay, and test crashes with real processes, not mocks.

## Evidence

- `docs/failure_scenarios.md`, Scenario 8
- `tests/test_failure_scenarios.py` (scenario 8, 6 tests), `tests/crash_helper.py`,
  `tests/test_restart.py`
- Planted bugs caught: async checkpoints, the decision written again on replay, no
  recovery at start, a second reviewer refused with the run left stuck
