"""Phase 9 step 4: every investigation leaves a complete audit record, the review log
cannot be changed afterwards, and reviewed results become supplier history."""

import sqlite3
import sys
from datetime import date
from pathlib import Path

import pytest

from auditlens.audit import audit_record
from auditlens.db.repo import connect
from auditlens.pipeline import Pipeline
from auditlens.tools.supplier_history import supplier_history

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_review_flow as flow
from test_pipeline import CLEAN
from test_resume import OK, flagged_llm, resume
from test_review_flow import MODEL, WRONG_TOTAL, Case

db, conns, saver = flow.db, flow.conns, flow.saver

NEW_SUPPLIER = {
    "supplier_name": "Falcon Office Supplies LLC",
    "supplier_trn": "100555666700003",
}


def hash_of(n: int) -> str:
    return f"{n:064x}"


# --- what every record holds ----------------------------------------------------------


def test_a_reviewed_run_has_the_full_record(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    resume(case, OK)
    record = audit_record(case.rw, case.run_id)
    assert record["model"] == MODEL
    assert record["status"] == "completed"
    assert record["created_at"] and record["finished_at"]
    assert record["raw_decision"] == "clear"  # what the agent said
    assert record["final_decision"] == "flag"  # what the gate made of it
    assert record["overrides"] and record["overrides"][0]["to_decision"] == "flag"
    assert record["needs_human"] is True
    events = [e["event"] for e in record["trace"]]
    assert events[0] == "tool_call" and "policy_gate" in events
    assert events[-3:] == ["review", "review_recorded", "stored"]
    review = record["review"]
    assert {k: review[k] for k in ("reviewer", "decision", "reason")} == OK
    assert review["decided_at"]
    assert record["outcome"] == "clear"  # the reviewer overrode the gate, with a reason
    assert record["stored_invoice"]["status"] == "cleared"


def test_a_run_without_review_says_so(conns, saver):
    case = Case(conns, saver)
    case.start()
    record = audit_record(case.rw, case.run_id)
    assert record["review"] is None
    assert record["needs_human"] is False
    assert record["outcome"] == record["final_decision"] == "clear"
    assert record["stored_invoice"]["status"] == "cleared"


def test_a_waiting_run_has_no_outcome_yet(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    record = audit_record(case.rw, case.run_id)
    assert record["status"] == "awaiting_review"
    assert record["final_decision"] == "flag"
    assert record["review"] is None and record["outcome"] is None
    assert record["stored_invoice"] is None


def test_a_duplicate_points_to_the_stored_invoice(conns, saver):
    """A different file with the same supplier and invoice number: not stored again."""
    first = Case(conns, saver)
    first.start()
    second = Case(conns, saver, file_hash=hash_of(9))
    second.start()
    waiting = audit_record(second.rw, second.run_id)
    assert waiting["status"] == "awaiting_review" and waiting["stored_invoice"] is None
    second.resume(reviewer="sufian", decision="approve_recommendation")
    a, b = audit_record(first.rw, first.run_id), audit_record(second.rw, second.run_id)
    assert b["duplicate_of"] == a["stored_invoice"]["id"]
    assert b["stored_invoice"] == a["stored_invoice"]


def test_a_waiting_resubmission_shows_no_stored_invoice_yet(conns, saver):
    """The same file again: the earlier run stored it, this one has decided nothing."""
    Case(conns, saver).start()
    again = Case(conns, saver)
    again.start()
    record = audit_record(again.rw, again.run_id)
    assert record["status"] == "awaiting_review"
    assert record["stored_invoice"] is None and record["outcome"] is None


def test_unknown_run(conns):
    with pytest.raises(LookupError):
        audit_record(conns[0], "no-such-run")


def test_the_pipeline_records_the_configured_model(db, tmp_path):
    from auditlens.agent.checkpoint import close_checkpointer, open_checkpointer
    from auditlens.config import settings

    saver = open_checkpointer(tmp_path / "cp.db")
    try:
        pipeline = Pipeline(flagged_llm(), db, checkpointer=saver)
        result = pipeline.run(CLEAN)
        pipeline.resume(result.run_id, "sufian", "approve_recommendation")
    finally:
        close_checkpointer(saver)
    conn = connect(db, read_only=True)
    try:
        record = audit_record(conn, result.run_id)
    finally:
        conn.close()
    assert record["model"] == settings.ollama_model
    assert record["extracted"]["invoice_number"] == "INV-2824"
    assert record["outcome"] == "flag" and record["stored_invoice"]["status"] == "flagged"
    assert record["review"]["decision"] == "approve_recommendation"


# --- the review log cannot be rewritten -----------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE review_log SET decision = 'override_clear', reason = 'changed later'",
        "DELETE FROM review_log",
        (
            "INSERT OR REPLACE INTO review_log (id, run_id, reviewer, decision, decided_at)"
            " SELECT id, run_id, 'someone else', decision, decided_at FROM review_log"
        ),
    ],
)
def test_a_recorded_review_cannot_be_changed(conns, saver, sql):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    case.resume(**OK)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        case.rw.execute(sql)
    assert case.reviews() == [tuple(OK.values())]


# --- the memory is data: a review changes what the next investigation sees -------------


def test_a_cleared_invoice_becomes_supplier_history(conns, saver):
    first = Case(conns, saver, file_hash=hash_of(1), invoice_number="FOS-1", **NEW_SUPPLIER)
    assert supplier_history(first.ro, first.inv).is_new_supplier
    final = first.start()
    assert "new supplier: no earlier invoices on record" in final["human_reasons"]
    first.resume(reviewer="sufian", decision="approve_recommendation")

    history = supplier_history(first.ro, first.inv)
    assert not history.is_new_supplier
    # the next invoice from this supplier is no longer treated as unknown
    second = Case(
        conns,
        saver,
        file_hash=hash_of(2),
        invoice_number="FOS-2",
        invoice_date=date(2026, 10, 5),
        **NEW_SUPPLIER,
    )
    final = second.start()
    assert not any("new supplier" in r for r in final["human_reasons"])
    assert final["needs_human"] is False, final["overrides"]
    assert second.run()["status"] == "completed"


def test_a_cleared_invoice_is_checked_against_later_ones(conns, saver):
    """Same supplier, total and date as a reviewed invoice, but a new number and file:
    the duplicate check finds it only because the review stored the first one."""
    first = Case(conns, saver, file_hash=hash_of(4), invoice_number="FOS-4", **NEW_SUPPLIER)
    first.start()
    first.resume(reviewer="sufian", decision="approve_recommendation")
    second = Case(conns, saver, file_hash=hash_of(5), invoice_number="FOS-5", **NEW_SUPPLIER)
    final = second.start()
    assert final["final_decision"] == "flag"
    assert "possible duplicate of invoice FOS-4" in final["overrides"][0]["reason"]


def test_a_request_info_review_leaves_no_history(conns, saver):
    case = Case(conns, saver, file_hash=hash_of(3), invoice_number="FOS-3", **NEW_SUPPLIER)
    case.start()
    case.resume(reviewer="sufian", decision="request_info")
    assert supplier_history(case.ro, case.inv).is_new_supplier
