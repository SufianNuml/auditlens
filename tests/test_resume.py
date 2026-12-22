"""Phase 9 step 3: resuming a paused run with the reviewer's decision.

The rules are enforced in code, before anything reaches the graph: an override needs a
reason, a run can be decided only once, and only a run that is waiting.
"""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from auditlens.agent.checkpoint import close_checkpointer, open_checkpointer
from auditlens.agent.run import ReviewNotPending, resume_review
from auditlens.db.repo import connect, update_run
from auditlens.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_review_flow as flow
from agent_fakes import asks, call
from test_pipeline import CLEAN, EXTRACTED, PipelineLLM, saved
from test_review_flow import WRONG_TOTAL, Case

# the same fixtures as the step 2 tests: a private database copy and a checkpoint file
db, conns, saver = flow.db, flow.conns, flow.saver

OK = {"reviewer": "sufian", "decision": "override_clear", "reason": "Supplier confirmed"}


@pytest.fixture
def paused(conns, saver) -> Case:
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    assert case.run()["status"] == "awaiting_review"
    return case


def resume(case: Case, answer: dict, **kw):
    return resume_review(case.graph([]), case.rw, case.run_id, answer, **kw)


# --- the decision is checked before it is sent --------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        {**OK, "reason": ""},
        {**OK, "reason": "   "},
        {**OK, "reason": None},
        {**OK, "decision": "override_flag", "reason": ""},
        {**OK, "reviewer": " "},
        {**OK, "decision": "delete_invoice"},
    ],
)
def test_a_bad_decision_changes_nothing(paused, answer):
    with pytest.raises(ValidationError):
        resume(paused, answer)
    assert paused.run()["status"] == "awaiting_review"
    assert paused.reviews() == []
    assert paused.waiting()
    assert "error" not in paused.pending()  # it never reached the graph


def test_the_decision_is_applied_and_traced(paused):
    entries = []
    before = paused.run()["trace_json"]
    final = resume(paused, OK, on_entry=entries.append)
    assert final["review"] == OK
    assert paused.reviews() == [("sufian", "override_clear", "Supplier confirmed")]
    assert paused.run()["status"] == "completed"
    trace = paused.run()["trace_json"]
    assert trace[: len(before)] == before  # the investigation's trace is kept
    added = trace[len(before) :]
    assert added == entries
    assert [e["event"] for e in added] == ["review", "review_recorded", "stored"]
    assert [e["seq"] for e in trace] == list(range(1, len(trace) + 1))


def test_a_run_is_decided_only_once(paused):
    resume(paused, OK)
    with pytest.raises(ReviewNotPending, match="completed"):
        resume(paused, {"reviewer": "other", "decision": "approve_recommendation"})
    assert len(paused.reviews()) == 1


def test_unknown_run(paused):
    with pytest.raises(LookupError):
        resume_review(paused.graph([]), paused.rw, "no-such-run", OK)


def test_a_run_that_never_paused_cannot_be_resumed(conns, saver):
    case = Case(conns, saver)
    case.start()  # clean: stored straight away
    with pytest.raises(ReviewNotPending, match="completed"):
        resume(case, OK)


def test_a_waiting_run_without_its_checkpoint_is_refused(conns, saver):
    """The row says awaiting_review but the checkpoints were lost: nothing to resume."""
    case = Case(conns, saver)
    update_run(case.rw, case.run_id, status="awaiting_review")
    with pytest.raises(ReviewNotPending, match="no paused investigation"):
        resume(case, OK)
    assert case.reviews() == []


# --- through the pipeline, with a restart in between ---------------------------------


def flagged_llm():
    wrong = {**EXTRACTED, "total": str(float(EXTRACTED["total"]) + 10)}
    return PipelineLLM(extractions=[wrong], replies=[asks(call("verify_calculations"))])


def review_rows(db_path, run_id):
    conn = connect(db_path, read_only=True)
    try:
        rows = conn.execute(
            "SELECT reviewer, decision, reason FROM review_log WHERE run_id = ?", (run_id,)
        )
        return [tuple(r) for r in rows]
    finally:
        conn.close()


def test_pipeline_pauses_then_resumes_after_a_restart(db, tmp_path):
    cp = tmp_path / "checkpoints.db"
    saver = open_checkpointer(cp)
    result = Pipeline(flagged_llm(), db, checkpointer=saver).run(CLEAN)
    close_checkpointer(saver)  # the app stops
    assert result.status == "awaiting_review"
    assert result.final_decision == "flag" and result.needs_human is True

    saver = open_checkpointer(cp)  # the app starts again
    try:
        run = Pipeline(PipelineLLM(extractions=[]), db, checkpointer=saver).resume(
            result.run_id, "sufian", "approve_recommendation"
        )
    finally:
        close_checkpointer(saver)
    assert run["status"] == "completed" and run["finished_at"]
    assert review_rows(db, result.run_id) == [("sufian", "approve_recommendation", None)]


def test_pipeline_resume_refuses_an_override_without_reason(db, tmp_path):
    saver = open_checkpointer(tmp_path / "checkpoints.db")
    try:
        pipeline = Pipeline(flagged_llm(), db, checkpointer=saver)
        result = pipeline.run(CLEAN)
        with pytest.raises(ValidationError, match="needs a reason"):
            pipeline.resume(result.run_id, "sufian", "override_clear", "  ")
    finally:
        close_checkpointer(saver)
    assert saved(db, result.run_id)["status"] == "awaiting_review"
    assert review_rows(db, result.run_id) == []


def test_pipeline_without_checkpointer_cannot_resume(db):
    with pytest.raises(ValueError, match="checkpointer"):
        Pipeline(PipelineLLM(), db).resume("any", "sufian", "approve_recommendation")


def test_evaluation_mode_is_unchanged(db):
    """No checkpointer: the run stops after the gate and stores no invoice."""
    llm = PipelineLLM(replies=[asks(call("verify_calculations"))])
    result = Pipeline(llm, db).run(CLEAN)
    assert result.status == "investigating"
    conn = connect(db, read_only=True)
    try:
        assert conn.execute("SELECT count(*) FROM review_log").fetchone()[0] == 0
        stored = conn.execute(
            "SELECT count(*) FROM invoices WHERE invoice_number = ?",
            (EXTRACTED["invoice_number"],),
        ).fetchone()[0]
    finally:
        conn.close()
    assert stored == 0


def test_only_a_run_marked_awaiting_review_can_be_resumed(paused):
    """The graph is still paused, but the run was closed another way (e.g. marked error):
    the run row decides, not only the checkpoint."""
    update_run(paused.rw, paused.run_id, status="error", error="stopped by hand")
    with pytest.raises(ReviewNotPending, match="error"):
        resume(paused, OK)
    assert paused.reviews() == []


def test_resuming_needs_no_model(db, tmp_path):
    """A reviewer can decide while Ollama is down: the model is never asked."""
    saver = open_checkpointer(tmp_path / "checkpoints.db")
    try:
        result = Pipeline(flagged_llm(), db, checkpointer=saver).run(CLEAN)
        run = Pipeline(None, db, checkpointer=saver).resume(
            result.run_id, "sufian", "approve_recommendation"
        )
    finally:
        close_checkpointer(saver)
    assert run["status"] == "completed"


def test_the_stand_in_model_refuses_to_be_called():
    from auditlens.pipeline import NoModel

    model = NoModel().bind_tools([]).with_structured_output(object)
    with pytest.raises(RuntimeError, match="must not be called"):
        model.invoke([])
