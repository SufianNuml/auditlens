"""The audit record of one investigation: everything needed to answer "who decided what,
on what evidence, and when", read back from the database in one place.

Where each part is kept:
  agent_runs   model, extracted fields, full trace, raw decision (the agent's), final
               decision (after the policy gate), overrides and why a person was asked,
               draft email, timestamps, duplicate_of
  review_log   the reviewer's name, decision, reason and time (append-only: triggers
               block update, delete and replace)
  invoices     the stored result, which later investigations read as supplier history

There is no model training: what the agent "learns" is this data. A reviewer who clears
an invoice adds to that supplier's history, and the next investigation sees it.
"""

import sqlite3

from auditlens.agent.review import outcome
from auditlens.db.repo import load_run


def reviews_of(conn: sqlite3.Connection, run_id: str) -> list[dict]:
    """Every review of a run, oldest first."""
    rows = conn.execute(
        "SELECT reviewer, decision, reason, decided_at FROM review_log"
        " WHERE run_id = ? ORDER BY id",
        (run_id,),
    )
    return [dict(r) for r in rows]


def stored_invoice(conn: sqlite3.Connection, run: dict) -> dict | None:
    """The invoice this run stored, or the earlier one it duplicates."""
    if run["status"] != "completed":
        return None
    if run["duplicate_of"] is not None:
        where, value = "id = ?", run["duplicate_of"]
    else:
        where, value = "file_hash = ?", run["file_hash"]
    row = conn.execute(f"SELECT id, status FROM invoices WHERE {where}", (value,)).fetchone()
    return dict(row) if row else None


def audit_record(conn: sqlite3.Connection, run_id: str) -> dict:
    """One run, with its review and its result. Raises LookupError for an unknown run."""
    run = load_run(conn, run_id)
    if run is None:
        raise LookupError(f"no run with id {run_id}")
    reviews = reviews_of(conn, run_id)
    policy = run["overrides_json"] or {}
    completed = run["status"] == "completed"
    return {
        "run_id": run["id"],
        "file_name": run["file_name"],
        "file_hash": run["file_hash"],
        "status": run["status"],
        "error": run["error"],
        "model": run["model"],
        "created_at": run["created_at"],
        "finished_at": run["finished_at"],
        "extracted": run["extracted_json"],
        "trace": run["trace_json"] or [],
        "steps": run["steps"],
        "raw_decision": run["raw_decision"],
        "confidence": run["confidence"],
        "reasoning": run["reasoning"],
        "final_decision": run["final_decision"],
        "overrides": policy.get("overrides", []),
        "needs_human": policy.get("needs_human"),
        "human_reasons": policy.get("human_reasons", []),
        "unsupported_evidence": policy.get("unsupported_evidence", []),
        "checks": policy.get("checks", []),  # empty for runs from before Phase 10
        "preflight": policy.get("preflight"),
        "draft_email": run["draft_email"],
        "review": reviews[-1] if reviews else None,
        # what was acted on: the gate's decision, unless a reviewer changed it
        "outcome": (
            outcome(run["final_decision"], reviews[-1] if reviews else None) if completed else None
        ),
        "stored_invoice": stored_invoice(conn, run),
        "duplicate_of": run["duplicate_of"],
    }
