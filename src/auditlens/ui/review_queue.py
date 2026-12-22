"""The Review Queue: which runs wait for a person, and sending a decision (testable).

The page only disables the override buttons until a reason is typed; the rule is
enforced again in the backend (ReviewDecision, then a CHECK in review_log), whatever
sends the decision.
"""

from pydantic import ValidationError

from auditlens.agent.run import ReviewNotPending
from auditlens.audit import audit_record
from auditlens.db.repo import connect, list_runs
from auditlens.ui.services import Services
from auditlens.ui.steps import DECISIONS

PRIORITY = {"flag": 0, "request_info": 1, "clear": 2}  # flagged first
CHOICES = {
    "approve_recommendation": "Approve recommendation",
    "override_clear": "Override to clear",
    "override_flag": "Override to flag",
    "request_info": "Request more information",
}
NEEDS_REASON = {"override_clear", "override_flag"}


def pending_runs(db_path: str) -> list[dict]:
    """Runs waiting for a person: flagged first, then oldest first."""
    conn = connect(db_path, read_only=True)
    try:
        runs = list_runs(conn, "awaiting_review")  # oldest first
    finally:
        conn.close()
    return sorted(runs, key=lambda r: PRIORITY.get(r["final_decision"], 0))  # stable sort


def can_submit(decision: str, reviewer: str, reason: str) -> bool:
    """For the buttons only: the backend checks again."""
    if not reviewer.strip():
        return False
    return bool(reason.strip()) or decision not in NEEDS_REASON


def submit(
    services: Services, run_id: str, reviewer: str, decision: str, reason: str | None
) -> tuple[bool, str]:
    """Resume the run with the decision. Returns (ok, message for the page). The reason
    is trimmed, and an empty one refused for an override, by the backend."""
    try:
        services.pipeline().resume(run_id, reviewer, decision, reason)
    except ValidationError as exc:
        return False, "Refused: " + "; ".join(e["msg"] for e in exc.errors())
    except (ReviewNotPending, LookupError) as exc:
        return False, f"Refused: {exc}"
    conn = connect(services.db_path, read_only=True)
    try:
        record = audit_record(conn, run_id)
    finally:
        conn.close()
    stored = record["stored_invoice"]
    kept = f"invoice stored as {stored['status']}" if stored else "no invoice stored yet"
    return True, (
        f"{CHOICES[decision]} recorded for {record['file_name']}. "
        f"Run {record['status']}; acted on: {DECISIONS[record['outcome']]}; {kept}."
    )
