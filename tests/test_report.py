"""Phase 10 step 4: the report panel. Real tools, gate and database; the model is
scripted. Records come from audit.audit_record, as on every page."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from auditlens.audit import audit_record
from auditlens.ui.report import (
    check_lines,
    field_rows,
    gate_notice,
    preflight_warnings,
    trace_rows,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_review_flow as flow
from agent_fakes import asks, call
from test_review_flow import WRONG_TOTAL, Case

db, conns, saver = flow.db, flow.conns, flow.saver


def record_of(case: Case) -> dict:
    return audit_record(case.rw, case.run_id)


def statuses(record: dict) -> dict:
    return {c["name"]: c["status"] for c in record["checks"]}


# --- the gate records what it checked --------------------------------------------------


def test_a_clean_invoice_passes_every_check(conns, saver):
    case = Case(conns, saver)
    case.start()
    assert statuses(record_of(case)) == {
        "calculations": "pass",
        "duplicates": "pass",
        "required_fields": "pass",
        "supplier": "pass",
        "injection": "pass",
    }


@pytest.mark.parametrize(
    ("changes", "name", "status", "words"),
    [
        (WRONG_TOTAL, "calculations", "fail", "total"),
        ({"supplier_trn": None}, "required_fields", "fail", "supplier_trn"),
        ({"supplier_trn": "100999888700003"}, "supplier", "fail", "TRN differs"),
        (
            {"supplier_name": "Falcon Office Supplies LLC", "supplier_trn": "100555666700003"},
            "supplier",
            "warn",
            "new supplier",
        ),
    ],
    ids=["wrong-total", "missing-trn", "trn-mismatch", "new-supplier"],
)
def test_each_problem_shows_in_its_row(conns, saver, changes, name, status, words):
    case = Case(conns, saver, **changes)
    case.start()
    row = next(c for c in record_of(case)["checks"] if c["name"] == name)
    assert row["status"] == status and words in row["detail"]


def test_a_duplicate_is_recorded_as_it_was_at_decision_time(conns, saver):
    """After the first copy is stored, its own report still says 'no earlier copy'."""
    first = Case(conns, saver)
    first.start()
    second = Case(conns, saver)
    second.start()
    assert statuses(record_of(first))["duplicates"] == "pass"
    assert statuses(record_of(second))["duplicates"] == "fail"


def test_injection_is_a_red_row(conns, saver):
    case = Case(conns, saver)
    state = flow.start_state(case.inv)
    state["preflight"]["injection_hits"] = ["ignore_instructions"]
    from auditlens.agent.run import investigate

    investigate(case.graph(), state, case.rw, case.run_id, "m")
    row = next(c for c in record_of(case)["checks"] if c["name"] == "injection")
    assert row["status"] == "fail" and "ignore_instructions" in row["detail"]


def test_the_preflight_facts_are_recorded(conns, saver):
    case = Case(conns, saver, supplier_trn=None)
    case.start()
    assert "supplier_trn" in record_of(case)["preflight"]["missing_fields"]


# --- what the panel says ----------------------------------------------------------------


def test_gate_notice_names_both_decisions_and_the_reason(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    notice = gate_notice(record_of(case))
    assert notice.startswith("Agent said **clear**; the policy gate changed it to **flag**")
    assert "calculation issues found" in notice


def test_no_notice_when_the_gate_agreed(conns, saver):
    case = Case(conns, saver)
    case.start()
    assert gate_notice(record_of(case)) is None


def test_notice_when_the_agent_gave_no_answer():
    record = {
        "overrides": [{"reason": "the agent gave no valid recommendation"}],
        "raw_decision": None,
        "final_decision": "flag",
    }
    assert gate_notice(record).startswith("The agent gave no valid recommendation")


def test_check_lines_use_marks_and_names():
    record = {"checks": [{"name": "calculations", "status": "fail", "detail": "VAT is wrong"}]}
    assert check_lines(record) == ["❌ **Calculations**: VAT is wrong"]


def test_field_rows_show_a_dash_for_missing_values():
    rows = field_rows({"supplier_name": "Gulf Tech", "supplier_trn": None})
    assert rows[0] == {"Field": "Supplier", "Value": "Gulf Tech"}
    assert rows[1] == {"Field": "TRN", "Value": "—"}
    assert field_rows(None) == []


def test_preflight_warnings():
    found = preflight_warnings(
        {"missing_fields": ["supplier_trn"], "ungrounded_amounts": ["999.00"], "injection_hits": []}
    )
    assert len(found) == 2 and "999.00" in found[1]
    assert preflight_warnings(None) == []


def test_trace_rows_show_calls_and_answers(conns, saver):
    case = Case(conns, saver)
    case.start()
    rows = trace_rows(record_of(case)["trace"])
    assert [r["Step"] for r in rows] == ["call verify_calculations", "verify_calculations answered"]
    assert rows[0]["Detail"] == "(no arguments)"


# --- the rendered panel -----------------------------------------------------------------


def panel(record: dict) -> AppTest:
    def script(record):
        from auditlens.ui.report import render_report

        render_report(record, key="test")

    app = AppTest.from_function(script, args=(record,), default_timeout=30).run()
    assert not app.exception, app.exception
    return app


def everything(app: AppTest) -> str:
    kinds = ("markdown", "warning", "info", "caption", "subheader", "code")
    return "\n".join(str(e.value) for k in kinds for e in getattr(app, k))


def test_the_panel_for_a_gate_override(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    app = panel(record_of(case))
    text = everything(app)
    assert "Agent said **clear**; the policy gate changed it to **flag**" in app.warning[0].value
    assert "❌ **Calculations**" in text and "✅ **Duplicates**" in text
    assert "amounts not printed in the PDF text: total" in app.info[0].value
    assert "Maths correct." in text  # the agent's reasons
    assert "waiting for a person" in text


def test_the_panel_lists_why_a_person_must_look(conns, saver):
    case = Case(
        conns, saver, supplier_name="Falcon Office Supplies LLC", supplier_trn="100555666700003"
    )
    case.start()
    app = panel(record_of(case))
    assert "A person must review this because" in app.info[0].value
    assert "new supplier" in app.info[0].value


def test_the_draft_email_can_be_edited_and_is_never_sent(conns, saver):
    replies = [asks(call("draft_supplier_query", issues=["missing_trn"]))]
    case = Case(conns, saver, replies=replies, supplier_trn=None)
    case.start()
    record = record_of(case)
    assert record["draft_email"]
    app = panel(record)
    box = app.text_area(key="test-email")
    assert box.value == record["draft_email"]
    box.input("Dear supplier, please send your TRN.").run()
    assert app.code[-1].value == "Dear supplier, please send your TRN."  # copy box follows
    labels = [b.label.lower() for b in app.button]
    assert not any("send" in label for label in labels)


def test_a_reviewed_run_shows_the_review(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    case.resume(reviewer="sufian", decision="override_clear", reason="Credit note seen")
    text = everything(panel(record_of(case)))
    assert "Reviewed by sufian: override_clear (Credit note seen)" in text
    assert "Acted on: clear" in text


def test_a_run_from_before_phase_10_still_shows(conns, saver):
    case = Case(conns, saver)
    case.start()
    record = record_of(case)
    record["checks"], record["preflight"] = [], None  # as stored before checks existed
    assert "No checks recorded for this run." in everything(panel(record))
