"""Phase 10 step 5: Review Queue, History and Evaluation pages. Runs are created with the
real pipeline (scripted model) in a temporary database; never touches data/."""

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import auditlens.ui.services as services_module
from auditlens.db.repo import connect
from auditlens.ui.evaluation import (
    RESULTS,
    confusion_rows,
    false_clears,
    load_results,
    metric_rows,
)
from auditlens.ui.history import invoice_rows, run_rows
from auditlens.ui.investigate import investigate_upload
from auditlens.ui.review_queue import can_submit, pending_runs, submit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import asks, call
from test_investigate_page import clean_llm, make_services  # noqa: F401 - fixture
from test_pipeline import CLEAN, EXTRACTED, INVOICES, PipelineLLM
from test_resume import flagged_llm

MAIN = Path(__file__).resolve().parents[1] / "app" / "main.py"
FILES = [INVOICES / f"inv_0{n}_clean.pdf" for n in (1, 2, 3)]


def request_info_llm():
    """The agent asks for information: the gate keeps request_info (not a flag)."""
    from auditlens.schemas import Recommendation

    ask = Recommendation(
        decision="request_info", confidence=0.9, reasons=["Need the TRN."], evidence=[]
    )
    return PipelineLLM(
        extractions=[{**EXTRACTED, "supplier_trn": None}],
        replies=[asks(call("verify_calculations"))],
        finals=[ask],
    )


@pytest.fixture
def waiting(make_services):  # noqa: F811
    """Three runs waiting: request_info (oldest), flag, flag (newest)."""
    made = []
    for path, llm in zip(FILES, [request_info_llm(), flagged_llm(), flagged_llm()], strict=True):
        services = make_services(llm)
        outcome = investigate_upload(services, path.read_bytes(), path.name)
        assert outcome.result.status == "awaiting_review", outcome
        made.append(outcome.result)
    return services, made


def reviews(services) -> list[tuple]:
    conn = connect(services.db_path, read_only=True)
    try:
        rows = conn.execute("SELECT run_id, reviewer, decision, reason FROM review_log")
        return [tuple(r) for r in rows]
    finally:
        conn.close()


# --- the queue logic ------------------------------------------------------------------


def test_flagged_first_then_oldest(waiting):
    services, made = waiting
    assert [r["id"] for r in pending_runs(services.db_path)] == [
        made[1].run_id,  # flag, older
        made[2].run_id,  # flag, newer
        made[0].run_id,  # request_info
    ]


@pytest.mark.parametrize(
    ("decision", "reviewer", "reason", "ok"),
    [
        ("approve_recommendation", "sufian", "", True),
        ("request_info", "sufian", "", True),
        ("override_clear", "sufian", "", False),
        ("override_flag", "sufian", "   ", False),
        ("override_flag", "sufian", "TRN wrong", True),
        ("approve_recommendation", "  ", "", False),
    ],
)
def test_which_buttons_are_enabled(decision, reviewer, reason, ok):
    assert can_submit(decision, reviewer, reason) is ok


def test_submit_resumes_and_reports(waiting):
    services, made = waiting
    ok, message = submit(services, made[1].run_id, "sufian", "override_clear", " Paid already ")
    assert ok and "Override to clear recorded" in message and "stored as cleared" in message
    assert reviews(services) == [(made[1].run_id, "sufian", "override_clear", "Paid already")]
    assert made[1].run_id not in [r["id"] for r in pending_runs(services.db_path)]


def test_the_backend_refuses_what_the_buttons_would_block(waiting):
    services, made = waiting
    ok, message = submit(services, made[1].run_id, "sufian", "override_flag", "")
    assert not ok and "needs a reason" in message
    assert reviews(services) == []


def test_a_run_cannot_be_decided_twice(waiting):
    services, made = waiting
    submit(services, made[1].run_id, "sufian", "approve_recommendation", None)
    ok, message = submit(services, made[1].run_id, "other", "override_clear", "x")
    assert not ok and "not awaiting review" in message
    assert len(reviews(services)) == 1


# --- the pages ------------------------------------------------------------------------


@pytest.fixture
def open_page(monkeypatch):
    def open_(services, name, **query):
        monkeypatch.setattr(services_module, "get_services", lambda: services)
        monkeypatch.setattr(services_module, "model_status", lambda: (True, "ready"))
        app = AppTest.from_file(str(MAIN), default_timeout=60)
        for key, value in query.items():
            app.query_params[key] = value
        app.run()
        app.switch_page(f"pages/{name}.py").run()
        assert not app.exception, app.exception
        return app

    return open_


def buttons(app, run_id) -> dict:
    return {
        d: app.button(key=f"{d}-{run_id}")
        for d in ("approve_recommendation", "override_clear", "override_flag", "request_info")
    }


def test_an_empty_queue(make_services, open_page):  # noqa: F811
    app = open_page(make_services(PipelineLLM()), "2_Review_Queue")
    assert "Nothing waits for review." in [i.value for i in app.info]


def test_buttons_wait_for_a_name_and_overrides_for_a_reason(waiting, open_page):
    services, made = waiting
    run_id = made[1].run_id
    app = open_page(services, "2_Review_Queue")
    assert all(b.disabled for b in buttons(app, run_id).values())
    app.text_input(key="reviewer_input").input("sufian").run()
    enabled = {d: not b.disabled for d, b in buttons(app, run_id).items()}
    assert enabled == {
        "approve_recommendation": True,
        "override_clear": False,
        "override_flag": False,
        "request_info": True,
    }
    app.text_input(key=f"reason-{run_id}").input("Supplier sent a credit note").run()
    assert not buttons(app, run_id)["override_clear"].disabled


def test_a_decision_from_the_page(waiting, open_page):
    services, made = waiting
    run_id = made[1].run_id
    app = open_page(services, "2_Review_Queue")
    app.text_input(key="reviewer_input").input("sufian").run()
    app.text_input(key=f"reason-{run_id}").input("Total confirmed by phone").run()
    buttons(app, run_id)["override_flag"].click().run()
    assert not app.exception, app.exception
    assert "Override to flag recorded" in app.success[0].value
    assert reviews(services) == [(run_id, "sufian", "override_flag", "Total confirmed by phone")]
    assert "2 waiting" in [s.value for s in app.subheader]  # it left the queue


def test_the_name_survives_a_visit_to_another_page(waiting, open_page):
    services, _ = waiting
    app = open_page(services, "2_Review_Queue")
    app.text_input(key="reviewer_input").input("sufian").run()
    app.switch_page("pages/3_History.py").run()
    app.switch_page("pages/2_Review_Queue.py").run()
    assert app.text_input(key="reviewer_input").value == "sufian"


def test_history_lists_runs_and_opens_one_from_a_link(waiting, open_page):
    services, made = waiting
    rows = run_rows(services.db_path)
    assert [r["Run id"] for r in rows] == [m.run_id for m in reversed(made)]  # newest first
    app = open_page(services, "3_History", run=made[0].run_id)
    assert app.selectbox(key="history_run").value == made[0].run_id
    assert any("Need the TRN." in m.value for m in app.markdown)  # that run's reasons


def test_history_opens_a_resubmission(make_services, open_page):  # noqa: F811
    """Phase 11, scenario 7: the run that only recorded the same file again."""
    services = make_services(clean_llm())
    first = investigate_upload(services, CLEAN.read_bytes(), "a.pdf")
    again = investigate_upload(services, CLEAN.read_bytes(), "a copy.pdf")
    app = open_page(services, "3_History", run=again.result.run_id)
    notices = " ".join(w.value for w in app.warning)
    assert "The same file was uploaded again" in notices
    assert first.result.run_id in notices


def test_history_lists_stored_invoices(waiting):
    services, made = waiting
    before = invoice_rows(services.db_path)
    assert {r["Source"] for r in before} == {"earlier records"}  # the seed history
    submit(services, made[1].run_id, "sufian", "approve_recommendation", None)
    after = invoice_rows(services.db_path)
    assert after[0]["Source"] == "AuditLens" and after[0]["Status"] == "flagged"
    assert len(after) == len(before) + 1


# --- evaluation --------------------------------------------------------------------------


def test_the_saved_results_load_test_split_numbers_exact():
    results = {r["meta"]["label"]: r for r in load_results()}
    assert false_clears(results["final-test"]) == {"runs": 12, "raw": 0, "final": 0}
    assert false_clears(results["baseline-hard"])["raw"] == 3  # inv_16, caught by the gate
    assert false_clears(results["baseline-hard"])["final"] == 3
    assert false_clears(results["iter1-scan"])["final"] == 0
    # iteration 3: the agent alone cleared 7 that needed action; the gate caught all 7
    assert false_clears(results["iter3-maths-rule"]) == {"runs": 30, "raw": 7, "final": 0}
    rows = {r["Metric"]: r for r in metric_rows(results["final-test"])}
    assert rows["Decision accuracy"]["Value"] == "100%"
    assert rows["False clears after the policy gate"]["Goal"] == "met"
    assert sum(r["Runs"] for r in confusion_rows(results["final-test"])) == 15


def test_a_broken_or_foreign_json_file_is_skipped(tmp_path):
    (tmp_path / "notes.json").write_text(json.dumps({"hello": 1}), "utf-8")
    (tmp_path / "broken.json").write_text("{", "utf-8")
    good = json.loads((RESULTS / "2026-12-21_final-test.json").read_text("utf-8"))
    (tmp_path / "good.json").write_text(json.dumps(good), "utf-8")
    assert [r["file"] for r in load_results(tmp_path)] == ["good.json"]


def test_the_evaluation_page_opens_the_test_split(make_services, open_page):  # noqa: F811
    app = open_page(make_services(PipelineLLM()), "4_Evaluation")
    box = app.selectbox[0]
    assert "final-test" in box.options[box.index]  # the frozen test split first
    values = {m.label: m.value for m in app.metric}
    assert values["After the policy gate"] == "0 of 12"


def test_partial_results_are_marked(make_services, open_page):  # noqa: F811
    app = open_page(make_services(PipelineLLM()), "4_Evaluation")
    titles = app.selectbox[0].options
    assert any("stopped early" in t for t in titles)  # iteration 2 was stopped
