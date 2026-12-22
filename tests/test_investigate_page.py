"""Phase 10 step 3: the Investigate page. Real PDFs, reader, tools, gate and database;
only the model is scripted. Never touches data/ or needs Ollama."""

import sys
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import auditlens.ui.services as services_module
from auditlens.db.repo import connect, list_runs, update_run
from auditlens.reader.pdf import sha256_file
from auditlens.ui.investigate import file_hash, investigate_upload
from auditlens.ui.services import build_services
from auditlens.ui.steps import STAGES, step_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import asks, call
from test_pipeline import CLEAN, SCANNED, PipelineLLM, invalid
from test_resume import flagged_llm

MAIN = Path(__file__).resolve().parents[1] / "app" / "main.py"


@pytest.fixture
def make_services(tmp_path, seeded_db_path):
    made = []

    def make(llm):
        db = tmp_path / "app.db"
        if not db.exists():
            db.write_bytes(Path(seeded_db_path).read_bytes())
        services = build_services(db, tmp_path / "cp.db", llm=llm, upload_dir=tmp_path / "up")
        made.append(services)
        return services

    yield make
    for services in made:
        services.close()


def runs(services) -> list[dict]:
    conn = connect(services.db_path, read_only=True)
    try:
        return list_runs(conn)
    finally:
        conn.close()


def uploads(services) -> list[Path]:
    folder = Path(services.upload_dir)
    return sorted(folder.glob("*.pdf")) if folder.exists() else []


def clean_llm():
    return PipelineLLM(replies=[asks(call("verify_calculations"))])


# --- investigate_upload --------------------------------------------------------------


def test_a_pdf_is_saved_investigated_and_reported_live(make_services):
    services = make_services(flagged_llm())
    stages, entries = [], []
    outcome = investigate_upload(
        services, CLEAN.read_bytes(), "inv_01.pdf", stages.append, entries.append
    )
    assert outcome.kind == "done"
    assert outcome.result.status == "awaiting_review"
    assert stages == ["reading", "extracting", "investigating"]
    assert entries[0]["event"] == "tool_call"
    assert entries[-1]["event"] == "policy_gate"
    (saved,) = uploads(services)
    assert saved.name != "inv_01.pdf"  # stored under a random name
    assert runs(services)[0]["file_name"] == "inv_01.pdf"


def test_the_page_hash_is_the_pipeline_hash(make_services):
    services = make_services(clean_llm())
    outcome = investigate_upload(services, CLEAN.read_bytes(), "a.pdf")
    assert file_hash(CLEAN.read_bytes()) == sha256_file(str(CLEAN))
    assert runs(services)[0]["file_hash"] == file_hash(CLEAN.read_bytes())
    assert outcome.kind == "done"


def test_the_same_file_again_stops_before_any_model_call(make_services):
    first = clean_llm()
    services = make_services(first)
    investigate_upload(services, CLEAN.read_bytes(), "a.pdf")
    second = PipelineLLM(extractions=[])  # any model call would fail
    again = make_services(second)
    outcome = investigate_upload(again, CLEAN.read_bytes(), "renamed copy.pdf")
    assert outcome.kind == "duplicate"
    assert outcome.earlier["id"] == runs(services)[0]["id"]
    assert second.extraction_calls == 0 and second.prompts == []
    assert outcome.result.same_file_as == outcome.earlier["id"]
    repeat = [r for r in runs(again) if r["id"] == outcome.result.run_id]
    assert len(runs(again)) == 2 and repeat[0]["final_decision"] == "flag"  # recorded, flagged
    assert len(uploads(again)) == 1  # the copy was not saved


def test_a_file_whose_earlier_run_failed_can_be_tried_again(make_services):
    services = make_services(PipelineLLM(extractions=[invalid(), invalid(), invalid()]))
    failed = investigate_upload(services, CLEAN.read_bytes(), "a.pdf")
    assert failed.result.status == "error"
    retry = make_services(clean_llm())
    assert investigate_upload(retry, CLEAN.read_bytes(), "a.pdf").kind == "done"


def test_an_unfinished_run_does_not_block_the_file(make_services):
    """Only completed or waiting runs count: a run stuck in 'investigating' does not."""
    services = make_services(clean_llm())
    outcome = investigate_upload(services, CLEAN.read_bytes(), "a.pdf")
    conn = connect(services.db_path)
    update_run(conn, outcome.result.run_id, status="investigating")
    conn.close()
    assert investigate_upload(make_services(clean_llm()), CLEAN.read_bytes(), "a").kind == "done"


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"", "empty file"),
        (b"MZ\x90\x00 not a pdf", "not a PDF"),
        (b"%PDF-" + b"0" * (11 << 20), "too large"),
    ],
    ids=["empty", "exe", "too-large"],
)
def test_a_rejected_file_creates_nothing(make_services, data, reason):
    services = make_services(PipelineLLM(extractions=[]))
    outcome = investigate_upload(services, data, "x.pdf")
    assert outcome.kind == "rejected" and reason in outcome.message
    assert runs(services) == [] and uploads(services) == []


def test_ollama_down(make_services):
    services = make_services(PipelineLLM(extractions=[httpx.ConnectError("refused")]))
    outcome = investigate_upload(services, CLEAN.read_bytes(), "a.pdf")
    assert outcome.kind == "model_down" and "ollama serve" in outcome.message


# --- the live step lines ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "words"),
    [
        ({"event": "tool_call", "tool": "verify_calculations"}, "checking the arithmetic"),
        (
            {
                "event": "tool_result",
                "tool": "verify_calculations",
                "ok": False,
                "summary": None,
                "error": "boom",
            },
            "failed: boom",
        ),
        (
            {"event": "recommendation", "decision": "request_info", "confidence": 0.9},
            "request more information** (confidence 90%)",
        ),
        (
            {
                "event": "policy_gate",
                "final_decision": "flag",
                "overrides": [{}],
                "needs_human": True,
            },
            "changed the agent's decision",
        ),
    ],
)
def test_step_lines(entry, words):
    assert words in step_text(entry)


def test_every_stage_has_a_label():
    assert set(STAGES) == {"reading", "extracting", "investigating"}


# --- the page -----------------------------------------------------------------------------


@pytest.fixture
def page_with(make_services, monkeypatch):
    def run(llm):
        services = make_services(llm)
        monkeypatch.setattr(services_module, "get_services", lambda: services)
        monkeypatch.setattr(services_module, "model_status", lambda: (True, "ready"))
        # through the start page, as a browser does: page links resolve from there
        app = AppTest.from_file(str(MAIN), default_timeout=60).run()
        return app.switch_page("pages/1_Investigate.py").run(), services

    return run


def upload_and_go(app, path: Path, name=None):
    app.file_uploader(key="upload").upload(name or path.name, path.read_bytes(), "application/pdf")
    app.run()
    app.button(key="investigate").click().run()
    assert not app.exception, app.exception
    return app


def text_of(app) -> str:
    parts = [
        e.value for kind in ("markdown", "warning", "success", "error") for e in getattr(app, kind)
    ]
    return "\n".join(str(p) for p in parts)


def test_the_button_waits_for_a_file(page_with):
    app, _ = page_with(clean_llm())
    assert app.button(key="investigate").disabled


def test_a_flagged_invoice_on_the_page(page_with):
    app, services = page_with(flagged_llm())
    upload_and_go(app, CLEAN)
    shown = text_of(app)
    assert "Calling **verify_calculations**" in shown
    assert "Policy gate: final decision **flag**" in shown
    assert "A person must review it" in shown
    # the report panel follows, with the gate notice and the checks
    assert any("the policy gate changed it to **flag**" in w.value for w in app.warning)
    assert "❌ **Calculations**" in shown
    assert app.session_state["run_id"] == runs(services)[0]["id"]


def step_lines(app) -> list[str]:
    return [e.value for e in app.markdown if "Calling **" in e.value]


def test_each_step_is_shown_once(page_with):
    """Right after the run the status box shows the steps; after a later click (the
    status box is gone) the same steps are kept in an expander. Never both."""
    app, _ = page_with(clean_llm())
    upload_and_go(app, CLEAN)
    assert step_lines(app) == ["🔧 Calling **verify_calculations**: checking the arithmetic"]
    app.run()
    assert step_lines(app) == ["🔧 Calling **verify_calculations**: checking the arithmetic"]
    assert app.expander[0].label == "What the agent did"


def test_clicking_elsewhere_does_not_investigate_again(page_with):
    app, services = page_with(clean_llm())
    upload_and_go(app, CLEAN)
    app.run()  # any later click is a rerun; the file is still in the uploader
    app.run()
    assert len(runs(services)) == 1


def test_a_scanned_pdf_on_the_page(page_with):
    app, _ = page_with(PipelineLLM(extractions=[]))
    upload_and_go(app, SCANNED)
    assert "OCR is not supported in v1" in text_of(app)


def test_the_same_file_twice_on_the_page(page_with):
    app, services = page_with(clean_llm())
    upload_and_go(app, CLEAN)
    app.button(key="investigate").click().run()
    shown = text_of(app)
    assert "investigated before" in shown and "no model was called" in shown
    assert len(runs(services)) == 2  # the second upload is recorded, pointing to the first
