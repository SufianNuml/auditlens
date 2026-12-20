# The investigation agent

Code: `src/auditlens/agent/` (`state.py`, `prompts.py`, `graph.py`, `policy.py`, `trace.py`, `run.py`).

```
START -> agent --(tool calls)--> tools --> agent ...
              \--(stop)--------> finalize -> policy_gate -> END     (human review: Phase 9)
```

| Node | Job |
|---|---|
| `agent` | The model reads the system prompt and the conversation, then calls tools or stops. One model call = one step. |
| `tools` | Runs the chosen tools. Records each call in `tool_calls_made` and each failed result in `tool_errors`. |
| `finalize` | Asks the model for a structured `Recommendation` (decision, confidence, reasons, evidence). |
| `policy_gate` | Plain code recomputes the facts and sets `final_decision` (never looser than the agent's), `overrides`, `needs_human` and `human_reasons`. See `docs/guardrails.md`. |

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
`reasoning` and `draft_email`. The run stays `investigating`; the human review (Phase 9)
sets the final status. If the graph crashes, the trace so far is saved and the run is
marked `error`. Code: `agent/trace.py`, `agent/run.py`. Try it:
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
