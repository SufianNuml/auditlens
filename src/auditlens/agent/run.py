"""Run the graph for one agent_runs row: stream it, record the trace, save the outcome.

investigate  runs a new investigation up to its end, or up to the pause for a person
resume_review  sends the reviewer's decision to a paused run and lets it finish
finish_recorded  finishes a run whose decision was recorded before a crash (scenario 8)
"""

import json
import sqlite3
from collections.abc import Callable

from langchain_core.messages import ToolMessage
from langgraph.types import Command

from auditlens.agent.checkpoint import thread_config
from auditlens.agent.review import ReviewDecision
from auditlens.agent.state import AgentState
from auditlens.agent.trace import GATE_KEYS, Trace
from auditlens.db.repo import load_run, update_run
from auditlens.logging_setup import event

INTERRUPT = "__interrupt__"  # how LangGraph reports a pause in the stream
PAUSED_AT = ("human_review",)
# a decision was given, and the process stopped before the run was closed
PAST_PAUSE = (("record_review",), ("persist",))


class ReviewNotPending(Exception):
    """The run is not waiting for a reviewer: finished, failed, or never paused."""


class ReviewAlreadyRecorded(ReviewNotPending):
    """A decision was recorded before a crash; the run was finished with it, not with
    the new one."""


def _stream(graph, graph_input, run_id: str, trace: Trace, on_entry) -> tuple[dict | None, bool]:
    """Run the graph, adding each node's events to the trace. Returns the last state
    and whether the graph stopped at the pause for a person."""
    final, paused = None, False
    # "sync": each checkpoint is written before the next node starts. With the default
    # ("async") a crash could lose the last one, and the step that wrote to review_log
    # would run again after a restart (docs/failure_scenarios.md, scenario 8). Only with
    # a checkpointer: without one (evaluation), LangGraph 1.3 fails on "sync".
    durable = {"durability": "sync"} if graph.checkpointer else {}
    for mode, chunk in graph.stream(
        graph_input, thread_config(run_id), stream_mode=["updates", "values"], **durable
    ):
        if mode == "values":
            final = chunk
            continue
        for node, update in chunk.items():
            if node == INTERRUPT:  # the graph stopped at human_review
                paused = True
                continue
            for entry in trace.add(node, update):
                log_entry(run_id, entry)
                if on_entry:
                    on_entry(entry)
    return final, paused


def log_entry(run_id: str, entry: dict) -> None:
    """The trace entries that are also log events. Names and decisions only: no tool
    arguments or reasons (they can quote the invoice)."""
    if entry["event"] == "tool_call":
        event("tool_called", run_id, tool=entry["tool"])
    elif entry["event"] == "policy_gate":
        for override in entry["overrides"]:
            event(
                "gate_override",
                run_id,
                from_decision=override["from_decision"],
                decision=override["to_decision"],
            )


def latest_draft(messages: list) -> str | None:
    """The newest email drafted by draft_supplier_query in this run, if any."""
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and message.name == "draft_supplier_query":
            try:
                result = json.loads(str(message.content))
            except ValueError:
                continue
            if result.get("ok") is True:
                return result["data"]["draft"]
    return None


def investigate(
    graph,
    state: AgentState,
    conn: sqlite3.Connection,
    run_id: str,
    model: str,
    on_entry: Callable[[dict], None] | None = None,
) -> AgentState:
    """Stream the graph to the end and save the trace and the agent's answer in the run.

    on_entry is called with each trace entry as it happens (for printing live).
    Saves the agent's raw decision and the policy gate's final decision separately; the
    gap between them is measured in Phase 8. If the graph fails, the run is
    marked 'error' with the trace so far, and the exception is raised again.

    The graph runs under the run id as its thread id. A graph built with a RunStore
    either stores the result itself (status 'completed') or pauses for a reviewer: the
    run is then set to 'awaiting_review'. Without one, the run stays 'investigating'.
    """
    trace = Trace()
    update_run(conn, run_id, status="investigating", model=model)
    try:
        final, paused = _stream(graph, state, run_id, trace, on_entry)
    except Exception as exc:
        update_run(
            conn,
            run_id,
            status="error",
            error=f"{type(exc).__name__}: {exc}"[:500],
            trace_json=trace.entries,
        )
        raise

    rec = final["recommendation"]
    update_run(
        conn,
        run_id,
        trace_json=trace.entries,
        steps=final["steps"],
        raw_decision=rec["decision"] if rec else None,
        confidence=rec["confidence"] if rec else None,
        reasoning="\n".join(rec["reasons"]) if rec else None,
        draft_email=latest_draft(final["messages"]),
        final_decision=final["final_decision"],
        # the gate's findings, and the pre-flight facts it used, for the audit record
        overrides_json={
            **{k: final[k] for k in GATE_KEYS if k != "final_decision"},
            "checks": final["checks"],
            "preflight": final["preflight"],
        },
        **({"status": "awaiting_review"} if paused else {}),
    )
    if paused:
        event("awaiting_review", run_id, decision=final["final_decision"])
    return final


def resume_review(
    graph,
    conn: sqlite3.Connection,
    run_id: str,
    answer: dict,
    on_entry: Callable[[dict], None] | None = None,
) -> AgentState:
    """Send a reviewer's decision to a paused run; it is recorded, then the run is closed.

    answer: {"reviewer", "decision", "reason"}. Checked here before anything is sent,
    whatever screen it came from: raises pydantic.ValidationError (for example, an
    override with an empty reason) and the run keeps waiting, unchanged.
    Raises LookupError for an unknown run and ReviewNotPending for a run that is not
    waiting, so a decision can never be applied twice.

    graph: built with the same checkpointer and a RunStore. Only the nodes after the gate
    run, so it needs no tools. If a node fails, the trace so far is saved, the run stays
    'awaiting_review' and the error is raised. The decision is kept in the checkpoint: the
    next resume, or recovery when the app starts, finishes the run with it, and raises
    ReviewAlreadyRecorded for a newer decision (scenario 8).
    """
    review = ReviewDecision.model_validate(answer)
    run = load_run(conn, run_id)
    if run is None:
        raise LookupError(f"no run with id {run_id}")
    if run["status"] != "awaiting_review":
        raise ReviewNotPending(f"run {run_id} is {run['status']}, not awaiting review")
    paused_at = graph.get_state(thread_config(run_id)).next
    if paused_at in PAST_PAUSE:
        recorded = finish_recorded(graph, conn, run_id, on_entry)["review"]
        raise ReviewAlreadyRecorded(
            f"run {run_id} already had a decision, recorded before the app stopped: "
            f"{recorded['decision']} by {recorded['reviewer']}. The run was finished with "
            "that decision; yours was not applied."
        )
    if paused_at != PAUSED_AT:
        raise ReviewNotPending(f"run {run_id} has no paused investigation to resume")

    trace = Trace(run["trace_json"])
    try:
        final, paused = _stream(graph, Command(resume=review.model_dump()), run_id, trace, on_entry)
    finally:
        update_run(conn, run_id, trace_json=trace.entries)
    if paused:  # cannot happen after the check above; never report a waiting run as done
        raise ReviewNotPending(f"run {run_id} is still waiting: the decision was refused")
    event("review_recorded", run_id, decision=review.decision)
    return final


def finish_recorded(
    graph, conn: sqlite3.Connection, run_id: str, on_entry: Callable[[dict], None] | None = None
) -> AgentState | None:
    """Close a run whose reviewer's decision was given, but whose process stopped before
    the run was closed. The recorded decision is used: nobody is asked again, and the
    decision is never written twice (record_review skips a run that has one).

    Returns the final state, or None when the run is not in that position.
    """
    run = load_run(conn, run_id)
    if run is None or run["status"] != "awaiting_review":
        return None
    if graph.get_state(thread_config(run_id)).next not in PAST_PAUSE:
        return None
    trace = Trace(run["trace_json"])
    try:
        final, _paused = _stream(graph, None, run_id, trace, on_entry)
    finally:
        update_run(conn, run_id, trace_json=trace.entries)
    event("review_recovered", run_id, decision=final["review"]["decision"])
    return final
