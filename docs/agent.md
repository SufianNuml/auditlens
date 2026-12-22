# The investigation agent

Code: `src/auditlens/agent/` (`state.py`, `prompts.py`, `graph.py`, `policy.py`,
`review.py`, `checkpoint.py`, `trace.py`, `run.py`).

```
START -> agent --(tool calls)--> tools --> agent ...
              \--(stop)--------> finalize -> policy_gate --(needs a person)--> human_review -> record_review -> persist -> END
                                                      \--(no)--------------------------------------------> persist -> END
```

The nodes after `policy_gate` are on when the graph gets a `RunStore` and a checkpointer
(the app). Without them (the evaluation) the graph ends after `policy_gate`.

| Node | Job |
|---|---|
| `agent` | The model reads the system prompt and the conversation, then calls tools or stops. One model call = one step. |
| `tools` | Runs the chosen tools. Records each call in `tool_calls_made` and each failed result in `tool_errors`. |
| `finalize` | Asks the model for a structured `Recommendation` (decision, confidence, reasons, evidence). |
| `policy_gate` | Plain code recomputes the facts and sets `final_decision` (never looser than the agent's), `overrides`, `needs_human` and `human_reasons`. See `docs/guardrails.md`. |
| `human_review` | Pauses the run with `interrupt()` until a reviewer decides. Writes nothing (it reruns from its first line on resume). A decision that breaks the rules is refused and the run keeps waiting. |
| `record_review` | Appends the reviewer's decision to `review_log`. |
| `persist` | In one transaction: stores the invoice (unless it is already stored, or the outcome is `request_info`), updates the supplier's counts, sets the run to `completed`. Safe to run twice. |

## Human review (Phase 9)

A run that needs a person is saved in `data/checkpoints.db` (LangGraph `SqliteSaver`,
thread id = run id) and set to `awaiting_review`. It survives a restart.
`Pipeline.resume(run_id, reviewer, decision, reason)` (or `agent.run.resume_review`) sends
the decision. It is checked in code before it is sent:

| Rule | Enforced by |
|---|---|
| decision is one of `approve_recommendation`, `override_clear`, `override_flag`, `request_info` | `ReviewDecision` (and a CHECK in `review_log`) |
| an override needs a non-empty reason | `ReviewDecision` (and a CHECK in `review_log`) |
| a reviewer name is given | `ReviewDecision` (and a CHECK in `review_log`) |
| a run is decided once, and only while it waits | `resume_review`: the run must be `awaiting_review` and its graph paused at `human_review` |

What happens to the invoice: `approve_recommendation` keeps the gate's decision;
`override_clear` stores it as cleared, `override_flag` as flagged; `request_info` stores
nothing until the supplier answers.

Resuming needs no model: only the nodes after the gate run, and a stand-in model that
refuses every call is used, so a reviewer can decide while Ollama is down.

From the command line (until the app exists), each command a separate process:

```
python scripts/review.py investigate data/invoices/inv_05_calculation_error.pdf
python scripts/review.py queue
python scripts/review.py show RUN_ID
python scripts/review.py decide RUN_ID --reviewer sufian --decision override_flag --reason "..."
```

`tests/test_restart.py` checks the restart for real: one process starts a flagged run
and exits without closing anything (`os._exit`); new processes find it in the queue,
are refused a decision without a reason, and resume it once.
## Stopping conditions

Every run ends in exactly one of three ways, saved in `state["stop_reason"]`. Whatever
the reason, `finalize` runs once and the run ends.

| Condition | `stop_reason` | What happens | Test |
|---|---|---|---|
| Model stops calling tools | `no_more_tools` | Normal exit to `finalize` | `test_normal_exit` |
| Step budget reached (`MAX_AGENT_STEPS`, default 8) | `step_limit` | `step_limit_hit` set; the model is not asked again; the tools of its last turn still run; forced exit to `finalize`. Phase 7 sends these runs to a human. | `test_default_budget_is_eight_steps` |
| A tool call identical to an earlier one in the run | `repeated_call` | The repeated call is not run, and is removed before `finalize` so the model never sees a call without its result; forced exit to `finalize` | `test_repeat_exit` |

A tool error is not a stop: it is recorded in `tool_errors` as `{"tool", "error"}` and
the model gets its next turn, so it can react. Phase 7's policy gate escalates any run
with a tool error to a human. Errors recorded: a tool that reports `ok=false`, an unknown
tool name, and invalid issue codes. (`test_tool_error_is_recorded_and_does_not_end_the_run`)

### Details

- **What counts as identical.** Tool name plus the arguments the tool really takes. The
  model sometimes invents arguments for tools that take none (seen in the Phase 6 raw
  loop); those are ignored by the tool, so they are ignored here too.
- **LangGraph's own cap.** LangGraph stops a graph after a number of node runs
  (`recursion_limit`). Its default was 25 in older versions (a budget of 12 or more
  would crash on it) and is 10007 in 1.3. The graph sets it to `2 * max_steps + 3`,
  so our budget always decides. A `GraphRecursionError` therefore means a bug.
- **No valid recommendation.** If the model's answer is invalid twice (one retry with
  feedback), `recommendation` stays `None` and `finalize_error` says why. No decision is
  invented. Phase 7 sends these runs to a human.
- **Connection errors** (Ollama down) are not caught: the run fails loudly instead of
  producing a recommendation from nothing.

## The trace

Every run is streamed (`graph.stream(..., stream_mode=["updates", "values"])`) and each
thing that happens becomes one entry in `agent_runs.trace_json`: `seq`, `at` (UTC),
`elapsed_s`, `node`, `event`, then the details (`tool_call`, `tool_result`, `stop`,
`step_limit`, `recommendation`, `no_recommendation`, `policy_gate`). The same row gets
`steps`, `raw_decision` (the agent's), `final_decision` (the gate's), `overrides_json`
(`overrides`, `needs_human`, `human_reasons`, `unsupported_evidence`), `confidence`,
`reasoning` and `draft_email`. A resumed run adds `review`, `review_recorded` and
`stored` entries to the same trace. If the graph crashes, the trace so far is saved and
the run is marked `error`. Code: `agent/trace.py`, `agent/run.py`. Try it:
`python scripts/run_agent.py inv_01 inv_08 inv_12`.

## How a small local model fails, and what catches it

What `qwen2.5:7b` did in the Phase 6 runs on dev invoices, and the general failure modes.

| Failure | Seen in Phase 6? | What catches it |
|---|---|---|
| Answers without calling any tool, inventing findings | Not seen, but the model **skipped a needed tool**: in pass A it cleared inv_01 without `search_duplicates`. | The Phase 7 policy gate (`clear` needs the required checks to have run). The Phase 8 evaluation measures tool recall over all dev invoices. |
| Sees a problem but does not act on it | Yes: in the raw loop it noticed the missing TRN on inv_08 but drafted no query. | Fixed in the task message: pre-flight facts now name the tool's own issue code (`supplier_must_provide: ["missing_trn"]`). After that, inv_08 went straight to `draft_supplier_query`. |
| Calls the same tool repeatedly | Not seen. | Loop protection: `stop_reason = "repeated_call"`; the repeat is not run. Tested in `test_stopping.py`. |
| Malformed tool calls | Yes, harmless: it often sends made-up arguments (a copy of the invoice) to tools that take none. | The tools ignore arguments: the invoice comes from `RunContext`, never from the model. Loop protection ignores made-up arguments too. Unknown tool names and invalid issue codes become `tool_errors`. |
| Cites things that are not tools as evidence | Yes: `"pre-flight facts"`, `"missing_fields"` in `evidence`. | Phase 7: only real tool names that ran in this run count as evidence. |
| Ignores a failing result and still says `clear` | Not seen in these runs. | The Phase 7 policy gate overrides `clear` when a check failed or a tool errored. |
| No valid final answer | Not seen. | One retry with feedback, then `recommendation = None` and `finalize_error`; never an invented decision. |
| Follows the tool list in order, like a pipeline | Yes: inv_01 (clean) and inv_12 (new supplier, wrong total) got the same sequence, verify → duplicates → history, with different results and decisions. inv_08 got a different one. | Accepted for now: on a clean invoice, history is the only way to learn the supplier is known. Tried and reverted: rewording `get_supplier_history` to "use it when another check found a problem; not needed when the checks found nothing". The clean invoice still called it, and inv_12 (wrong total, new supplier) stopped calling it, missing a required check. A 7B model does not reliably follow conditional "use it when…" wording. Tool choice is measured in Phase 8, not tuned on three invoices. |

These are single runs at temperature 0 on dev invoices; the 5 test invoices were not used.

## The audit trail (Phase 9)

`audit.audit_record(conn, run_id)` reads back one investigation in one place:

| Question | Where it is kept |
|---|---|
| Which model? When? | `agent_runs.model`, `created_at`, `finished_at` |
| What did the agent read and do? | `extracted_json`, `trace_json` (every tool call and result) |
| What did the agent say, and what did the gate make of it? | `raw_decision`, `final_decision`, `overrides_json` (overrides, why a person must look, and since Phase 10 the gate's `checks` and the `preflight` facts) |
| Who decided, what, why, when? | `review_log` (append-only: triggers block update, delete and replace) |
| What was acted on and stored? | `outcome` (the gate's decision unless a reviewer changed it), the `invoices` row or `duplicate_of` |

There is no model retraining. What the agent "learns" is supplier history in the
database: a reviewed invoice is stored, so the next invoice from that supplier is no
longer treated as a new supplier, and a copy of it is caught as a duplicate. The memory
is data that a person can inspect and correct.

Limit: the reviewer is a typed name, not a login (see the README). Real role-based
access is a v2 item.

## Logs (Phase 9)

`logging_setup.py`: one JSON object per line, each with the run id, so one invoice's
whole journey is one search (`grep '"run_id": "<id>"'`). Call `setup_logging()` once at
start (the app; `python evals/run_eval.py --json-logs`).

```json
{"ts": "2026-12-22T10:15:02.114+00:00", "level": "INFO", "event": "gate_override", "run_id": "…", "from_decision": "clear", "decision": "flag"}
```

| Event | Fields |
|---|---|
| `run_started` | |
| `tool_called` | `tool` |
| `gate_override` | `from_decision`, `decision` |
| `awaiting_review` | `decision` |
| `review_recorded` | `decision` (the choice, not the reviewer's name) |
| `review_recovered` | `decision`: a decision recorded before a crash, applied when the app or review tool starts again |
| `run_finished` | `status`, `decision`, `steps`, `duration_s` |
| `run_error` | `error_type`, `duration_s` |

Logs hold ids, counts and decisions only. Never invoice text, extracted fields, tool
arguments (a model can invent arguments that quote the invoice), reasons, reviewer names,
model answers or exception messages. These stay in the database. Two layers enforce it:
`event()` refuses unknown events and fields, and the formatter writes only the listed
fields whatever a log call passes. A test runs a whole invoice journey at DEBUG level and
searches the logs for every invoice value and every line of the PDF text.

No hosted tracing service is used. It would send prompts and invoice data to a third
party, against "the data never leaves your machine". If one is ever added, the README
must say so, or a self-hosted option must be used.
