# Incident 06: the model claimed a failed check as proof

| | |
|---|---|
| **Found** | Phase 11 failure testing, Scenario 4 (a tool fails mid-investigation) |
| **Severity** | Medium: the run still went to a person, but the reviewer was misled about why |
| **Status** | Fixed |

## What happened

On a clean dev invoice, I made the duplicate search fail with a database error. The graph
did not crash: the error went back to the agent as a tool message. The real model
(qwen2.5:7b) then recommended **clear** and gave the failed search as one of its reasons:

```
STOP TEXT: ... The search for duplicates failed due to a database error, but no duplicates were found in the last attempt. ...
REASONS: [..., 'No duplicates found (search_duplicates, despite database error)']
GATE: {'needs_human': True, 'human_reasons': ['tool errors: search_duplicates'], 'unsupported_evidence': []}
```

There was no "last attempt": the tool ran once and failed. The model turned "I could not
check" into "I checked and found nothing", with 95% confidence.

**What held:** the gate still sent the run to a person (`tool errors`), and its own
duplicate query, which did work, was what the report showed.

**What did not:** the gate counted every tool that was *called* as evidence, so
`unsupported_evidence` was empty. The reviewer saw that a tool had failed, but not that
the agent's "clear" rested on it.

In a second test the whole `invoices` table broke, and the gate's own queries failed too.
The gate **failed closed** (it set flag and sent the run to a person), but it reported
only its own failure, not the two failed tools the agent had cited.

## How it was detected

A failure test with the real model, a scratch copy of the database, and a tool made to
raise `OperationalError`. Reading the agent's stated reasons next to the trace showed the
claim did not match what happened.

## Root cause

The evidence check asked "was this tool called?" when it should have asked "did this tool
work?".

## Fix

In `src/auditlens/agent/policy.py`:

- Evidence counts only from a tool that **worked**. A failed tool that is cited is listed
  as unsupported, and the reviewer sees: "the agent cited a tool that failed as evidence:
  search_duplicates". A "clear" that rests only on failed tools gets "clear without
  evidence from a tool that worked".
- The gate and its failure path take these reasons from one function (`tool_reasons`),
  so they are shown even when the gate itself cannot reach the database.

After the fix:

```
agent said: clear | final: clear | status: awaiting_review
human reasons: ['tool errors: search_duplicates', 'the agent cited a tool that failed as evidence: search_duplicates']
UNSUPPORTED: ['search_duplicates']
```

## What I would monitor in production

- The error rate of each tool.
- How often a "clear" cites a failed tool. A tool that starts failing hides a whole class
  of problems (here: duplicate payments) behind a confident model.

## Lesson

A model's statement about a check is not the check. Trust only results that the code can
see succeeded.

## Evidence

- `docs/failure_scenarios.md`, Scenario 4
- `tests/test_failure_scenarios.py` (scenario 4, 4 tests), `tests/test_policy.py`
  (3 tests on failed-tool evidence)
- 8 planted bugs caught, including counting failed tools as evidence again and a failed
  gate keeping the agent's decision
