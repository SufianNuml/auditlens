"""Run the graph for one agent_runs row: stream it, record the trace, save the outcome."""

import json
import sqlite3
from collections.abc import Callable

from langchain_core.messages import ToolMessage

from auditlens.agent.state import AgentState
from auditlens.agent.trace import GATE_KEYS, Trace
from auditlens.db.repo import update_run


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
    gap between them is measured in Phase 8. The run stays 'investigating' until the
    human review (Phase 9) sets its status. If the graph fails, the run is
    marked 'error' with the trace so far, and the exception is raised again.
    """
    trace = Trace()
    final = state
    update_run(conn, run_id, status="investigating", model=model)
    try:
        for mode, chunk in graph.stream(state, stream_mode=["updates", "values"]):
            if mode == "values":
                final = chunk
                continue
            for node, update in chunk.items():
                for entry in trace.add(node, update):
                    if on_entry:
                        on_entry(entry)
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
        overrides_json={k: final[k] for k in GATE_KEYS if k != "final_decision"},
    )
    return final
