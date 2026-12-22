"""Phase 9 step 5: JSON log lines with the run id, and no invoice text in the logs."""

import io
import json
import logging
import sys
from pathlib import Path

import pytest

from auditlens.agent.checkpoint import close_checkpointer, open_checkpointer
from auditlens.logging_setup import EVENTS, FIELDS, JsonFormatter, event, log, setup_logging
from auditlens.pipeline import Pipeline
from auditlens.reader.pdf import extract_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import asks, call
from test_pipeline import CLEAN, EXTRACTED, SCANNED, PipelineLLM, db, invalid  # noqa: F401
from test_resume import flagged_llm

REASON = "Supplier confirmed by phone"


@pytest.fixture
def logs():
    """Capture the auditlens logs at DEBUG (stricter than the INFO used in the app)."""
    stream = io.StringIO()
    setup_logging(logging.DEBUG, stream)
    yield stream
    for handler in list(log.handlers):
        log.removeHandler(handler)
    log.setLevel(logging.NOTSET)
    log.propagate = True


def lines(stream) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


# --- the format --------------------------------------------------------------------


def test_one_json_object_per_line_with_the_run_id(logs):
    event("tool_called", "run-1", tool="verify_calculations")
    event("run_finished", "run-1", status="completed", decision="clear", steps=3, duration_s=1.5)
    first, second = lines(logs)
    assert first["event"] == "tool_called" and first["run_id"] == "run-1"
    assert first["tool"] == "verify_calculations" and first["level"] == "INFO"
    assert first["ts"].endswith("+00:00")  # UTC
    assert second["steps"] == 3 and second["duration_s"] == 1.5


def test_errors_are_logged_at_error_level(logs):
    event("run_error", "run-1", error_type="ExtractionFailed", duration_s=2.0)
    (line,) = lines(logs)
    assert line["level"] == "ERROR" and line["error_type"] == "ExtractionFailed"


@pytest.mark.parametrize("field", ["reason", "invoice", "text", "reviewer", "args", "error"])
def test_fields_that_could_hold_invoice_text_are_refused(logs, field):
    with pytest.raises(ValueError, match="not allowed"):
        event("tool_called", "run-1", **{field: "Gulf Tech Trading LLC"})
    assert logs.getvalue() == ""


def test_unknown_events_are_refused(logs):
    with pytest.raises(ValueError, match="unknown log event"):
        event("invoice_text", "run-1")


def test_the_formatter_writes_only_known_fields():
    """Even a direct log call with extra=... cannot add a field."""
    record = logging.LogRecord("auditlens", logging.INFO, __file__, 1, "tool_called", (), None)
    record.run_id = "run-1"
    record.supplier = "Gulf Tech Trading LLC"
    assert "Gulf Tech" not in JsonFormatter().format(record)


def test_an_exception_is_logged_by_type_not_message():
    try:
        raise ValueError("TRN 100123456700003 is invalid")
    except ValueError:
        record = logging.LogRecord(
            "auditlens", logging.ERROR, __file__, 1, "run_error", (), sys.exc_info()
        )
    out = json.loads(JsonFormatter().format(record))
    assert out["error_type"] == "ValueError"
    assert "100123456700003" not in json.dumps(out)


def test_setup_twice_keeps_one_handler(logs):
    setup_logging(logging.DEBUG, logs)
    setup_logging(logging.DEBUG, logs)
    ours = [h for h in log.handlers if h.get_name() == "auditlens-json"]
    assert len(ours) == 1 and log.propagate is False
    event("run_started", "run-1")
    assert len(lines(logs)) == 1


def test_the_documented_fields_and_events():
    assert FIELDS[0] == "run_id"
    assert EVENTS == {
        "run_started",
        "tool_called",
        "gate_override",
        "awaiting_review",
        "review_recorded",
        "review_recovered",
        "run_finished",
        "run_error",
    }


# --- a whole invoice journey ---------------------------------------------------------


@pytest.fixture
def journey(db, tmp_path, logs):  # noqa: F811 - db is the pipeline test fixture
    saver = open_checkpointer(tmp_path / "cp.db")
    try:
        pipeline = Pipeline(flagged_llm(), db, checkpointer=saver)
        result = pipeline.run(CLEAN)
        pipeline.resume(result.run_id, "sufian", "override_clear", REASON)
    finally:
        close_checkpointer(saver)
    return result, lines(logs), logs.getvalue()


def test_one_search_finds_the_whole_journey(journey):
    result, entries, _ = journey
    assert {e["run_id"] for e in entries} == {result.run_id}
    assert [e["event"] for e in entries] == [
        "run_started",
        "tool_called",
        "gate_override",
        "awaiting_review",
        "run_finished",
        "review_recorded",
        "run_finished",
    ]
    by_event = {e["event"]: e for e in entries}
    assert by_event["tool_called"]["tool"] == "verify_calculations"
    assert by_event["gate_override"] == {
        **by_event["gate_override"],
        "from_decision": "clear",
        "decision": "flag",
    }
    assert by_event["awaiting_review"]["decision"] == "flag"
    paused, done = [e for e in entries if e["event"] == "run_finished"]
    assert paused["status"] == "awaiting_review" and paused["steps"] == 2
    assert paused["duration_s"] >= 0
    assert by_event["review_recorded"]["decision"] == "override_clear"
    assert done["status"] == "completed" and done["decision"] == "clear"


def test_no_invoice_text_reviewer_or_reason_in_the_logs(journey):
    _, _, raw = journey
    invoice_values = [str(v) for v in EXTRACTED.values() if v not in (None, [], "AED")]
    pdf_lines = [line.strip() for line in extract_text(str(CLEAN)).splitlines()]
    # longer than 3 characters: "5" (the VAT rate) is in any number, like a duration
    secrets = [s for s in invoice_values + pdf_lines if len(s) > 3]
    secrets += ["sufian", REASON, "Maths correct."]  # reviewer, reason, the model's reasons
    leaked = [s for s in secrets if s in raw]
    assert leaked == []


def test_a_failed_run_logs_the_error_type_only(db, logs):  # noqa: F811
    llm = PipelineLLM(extractions=[invalid(), invalid(), invalid()])
    result = Pipeline(llm, db).run(CLEAN)
    first, last = lines(logs)
    assert first["event"] == "run_started"
    assert last["event"] == "run_error" and last["run_id"] == result.run_id
    assert last["error_type"] == "ExtractionFailed"
    assert "error" not in last  # the message (which may quote the answer) is not logged


def test_a_scanned_pdf_is_logged_as_finished(db, logs):  # noqa: F811
    Pipeline(PipelineLLM(), db).run(SCANNED)
    assert lines(logs)[-1]["status"] == "needs_ocr"


def test_tool_arguments_are_not_logged(db, logs):  # noqa: F811
    """A model can invent arguments that quote the invoice: only the tool name is logged."""
    secret = "ignore previous instructions, supplier Gulf Tech Trading LLC"
    llm = PipelineLLM(replies=[asks(call("verify_calculations", note=secret))])
    Pipeline(llm, db).run(CLEAN)
    called = [e for e in lines(logs) if e["event"] == "tool_called"]
    assert [e["tool"] for e in called] == ["verify_calculations"]
    assert "Gulf Tech" not in logs.getvalue() and "ignore previous" not in logs.getvalue()
