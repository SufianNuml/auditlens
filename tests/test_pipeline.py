"""The pipeline from PDF to gate, with a fake model: real PDFs (dev split), real reader,
pre-flight, tools, graph, gate and database."""

import json
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from auditlens.db.repo import connect, list_runs, load_run
from auditlens.pipeline import Pipeline, RunResult
from auditlens.reader.upload import UploadRejected
from auditlens.schemas import Recommendation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import CLEAR, FakeChat, asks, call, raw_answer

ROOT = Path(__file__).resolve().parents[1]
INVOICES = ROOT / "data" / "invoices"
CLEAN = INVOICES / "inv_01_clean.pdf"  # dev
SCANNED = INVOICES / "inv_14_scanned.pdf"  # dev
LABEL = json.loads((ROOT / "data" / "labels" / "inv_01.json").read_text("utf-8"))
EXTRACTED = {**LABEL["expected_fields"], "currency": "AED", "line_items": []}


class Extraction:
    def __init__(self, owner):
        self.owner = owner

    def invoke(self, prompt):
        self.owner.extraction_calls += 1
        answer = self.owner.extractions.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return raw_answer(answer)


class PipelineLLM(FakeChat):
    """Answers the extraction call and then plays the agent, like the real model does."""

    def __init__(self, extractions=(EXTRACTED,), replies=(), finals=(CLEAR,)):
        super().__init__(replies, finals)
        self.extractions = list(extractions)
        self.extraction_calls = 0

    def with_structured_output(self, schema, **_kwargs):
        return (
            super().with_structured_output(schema) if schema is Recommendation else Extraction(self)
        )


def invalid() -> ValidationError:
    try:
        Recommendation(decision="maybe", confidence=2, reasons=[], evidence=[])
    except ValidationError as exc:
        return exc


@pytest.fixture
def db(tmp_path, seeded_db_path):
    path = tmp_path / "run.db"
    path.write_bytes(Path(seeded_db_path).read_bytes())
    return str(path)


def saved(db, run_id):
    conn = connect(db, read_only=True)
    try:
        return load_run(conn, run_id)
    finally:
        conn.close()


def test_clean_invoice_runs_to_the_gate_and_is_saved(db):
    llm = PipelineLLM(replies=[asks(call("verify_calculations")), asks(call("search_duplicates"))])
    entries = []
    result = Pipeline(llm, db, on_entry=entries.append).run(CLEAN)
    assert isinstance(result, RunResult)
    assert result.status == "investigating" and result.error is None
    assert result.invoice["invoice_number"] == "INV-2824"
    assert result.raw_decision == "clear"
    assert result.final_decision in {"clear", "flag", "request_info"}
    assert result.tools_called == ["verify_calculations", "search_duplicates"]
    assert result.steps == 3 and result.stop_reason == "no_more_tools"
    assert result.extraction_retries == 0
    row = saved(db, result.run_id)
    assert row["file_name"] == "inv_01_clean.pdf"
    assert row["raw_decision"] == "clear" and row["final_decision"] == result.final_decision
    assert row["extracted_json"]["invoice_number"] == "INV-2824"
    assert row["trace_json"] == entries and entries


def test_display_name_is_stored_not_the_path(db):
    result = Pipeline(PipelineLLM(), db).run(CLEAN, display_name="supplier upload.pdf")
    assert saved(db, result.run_id)["file_name"] == "supplier upload.pdf"


def test_scanned_invoice_never_reaches_the_model(db):
    llm = PipelineLLM()
    result = Pipeline(llm, db).run(SCANNED)
    assert result.status == "needs_ocr"
    assert llm.extraction_calls == 0 and llm.prompts == []
    assert result.tools_called == [] and result.final_decision is None
    assert saved(db, result.run_id)["status"] == "needs_ocr"


def test_invalid_extraction_answers_are_counted(db):
    result = Pipeline(PipelineLLM(extractions=[invalid(), None, EXTRACTED]), db).run(CLEAN)
    assert result.extraction_retries == 2
    assert result.status == "investigating"


def test_failed_extraction_is_saved_as_an_error_not_raised(db):
    llm = PipelineLLM(extractions=[invalid(), invalid(), invalid()])
    result = Pipeline(llm, db).run(CLEAN)
    assert result.status == "error" and "ExtractionFailed" in result.error
    assert result.extraction_retries == 3 and result.final_decision is None
    assert llm.prompts == []  # the agent never ran
    row = saved(db, result.run_id)
    assert row["status"] == "error" and row["error"] == result.error


def test_agent_crash_is_saved_with_its_trace(db):
    llm = PipelineLLM(replies=[asks(call("verify_calculations"))], finals=[RuntimeError("boom")])
    result = Pipeline(llm, db).run(CLEAN)
    assert result.status == "error" and "boom" in result.error
    row = saved(db, result.run_id)
    assert row["status"] == "error"
    assert [e["event"] for e in row["trace_json"]][:2] == ["tool_call", "tool_result"]


def test_model_timeout_is_a_run_error(db):
    result = Pipeline(PipelineLLM(extractions=[httpx.ReadTimeout("slow")]), db).run(CLEAN)
    assert result.status == "error" and "ReadTimeout" in result.error


@pytest.mark.parametrize("exc", [httpx.ConnectError("refused"), ConnectionError("down")])
def test_unreachable_model_stops_everything(db, exc):
    with pytest.raises(type(exc)):
        Pipeline(PipelineLLM(extractions=[exc]), db).run(CLEAN)
    conn = connect(db, read_only=True)
    [run] = list_runs(conn)
    conn.close()
    assert run["status"] == "error" and run["error"] == "model server unreachable"


def test_rejected_file_creates_no_run(db, tmp_path):
    fake = tmp_path / "invoice.pdf"
    fake.write_bytes(b"MZ not a pdf")
    with pytest.raises(UploadRejected):
        Pipeline(PipelineLLM(), db).run(fake)
    conn = connect(db, read_only=True)
    assert list_runs(conn) == []
    conn.close()


def test_tools_get_a_read_only_connection(db, monkeypatch):
    import sqlite3

    from auditlens import pipeline

    refused = []
    real = pipeline.build_tools

    def spy(ctx, conn, llm):
        try:
            conn.execute("DELETE FROM invoices")
        except sqlite3.OperationalError as exc:
            refused.append(str(exc))
        return real(ctx, conn, llm)

    monkeypatch.setattr(pipeline, "build_tools", spy)
    Pipeline(PipelineLLM(), db).run(CLEAN)
    assert refused and "readonly" in refused[0]
