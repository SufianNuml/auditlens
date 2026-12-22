"""Phase 10 step 6: failure states. What the user is told when a run does not end in a
report, and the Try again button. Never touches data/ or needs Ollama."""

import sys
from pathlib import Path

import httpx
import pymupdf
import pytest

from auditlens.config import settings
from auditlens.ui.failures import OCR, from_error, model_down, refused
from auditlens.ui.investigate import investigate_saved, investigate_upload

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_investigate_page import make_services, page_with, runs, text_of, upload_and_go
from test_pipeline import CLEAN, EXTRACTED, SCANNED, PipelineLLM, invalid

__all__ = ["make_services", "page_with"]  # pytest fixtures, used by name below

# --- the messages ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "title"),
    [
        ("unsupported page count: 9", "File refused: too many pages (9; at most 5)."),
        ("unsupported page count: 0", "File refused: the PDF has no pages."),
        ("PDF is password-protected", "File refused: the PDF is password protected."),
        ("file too large (limit 10 MB)", "File refused: file too large (limit 10 MB)."),
        ("not a PDF file", "File refused: not a PDF file."),
    ],
)
def test_refused_files_say_why_in_plain_words(reason, title):
    failure = refused(reason)
    assert failure.title == title
    assert not failure.retry  # the same file would be refused again


@pytest.mark.parametrize(
    ("error", "title", "fix"),
    [
        ("model server unreachable", "The local model is not running.", "ollama serve"),
        (
            f'ResponseError: model "{settings.ollama_model}" not found, try pulling it first',
            f"The model {settings.ollama_model} is not installed.",
            f"ollama pull {settings.ollama_model}",
        ),
        ("ReadTimeout: timed out", "The model took too long to answer.", ""),
        (
            "ExtractionFailed: no valid answer in 3 attempts; last problem: x",
            "could not read the invoice fields",
            "",
        ),
        ("KeyError: 'x'", "The investigation failed.", ""),
    ],
    ids=["down", "not-pulled", "timeout", "extraction", "other"],
)
def test_run_errors_get_a_title_a_fix_and_a_retry(error, title, fix):
    failure = from_error(error)
    assert title in failure.title
    assert failure.fix == fix
    assert failure.retry


def test_the_timeout_message_names_the_limit():
    detail = from_error("ReadTimeout: timed out").detail
    assert f"{settings.llm_timeout_s:.0f} seconds" in detail and "LLM_TIMEOUT_S" in detail


def test_an_unknown_error_is_shown_as_it_is():
    assert from_error("KeyError: 'x'").detail == "KeyError: 'x'"


def test_a_pdf_error_stored_in_a_run_is_a_refusal():
    assert from_error("PdfReadError: PDF is password-protected").title == (
        "File refused: the PDF is password protected."
    )


def test_model_down_tells_how_to_start_it():
    failure = model_down()
    assert failure.fix == "ollama serve" and failure.retry


# --- investigate_saved: the retry -------------------------------------------------------


def test_a_retry_reuses_the_saved_file_as_a_new_run(make_services):
    llm = PipelineLLM(extractions=[invalid(), invalid(), invalid(), EXTRACTED])
    services = make_services(llm)
    failed = investigate_upload(services, CLEAN.read_bytes(), "a.pdf")
    assert failed.result.status == "error"
    again = investigate_saved(services, failed.path, failed.display_name)
    assert again.kind == "done" and again.result.status in ("completed", "awaiting_review")
    assert again.path == failed.path
    statuses = {r["id"]: r["status"] for r in runs(services)}
    assert statuses[failed.result.run_id] == "error"  # the failed run is kept
    assert again.result.run_id != failed.result.run_id


def test_a_retry_while_the_model_is_down_says_so(make_services):
    services = make_services(PipelineLLM(extractions=[httpx.ConnectError("refused")]))
    first = investigate_upload(services, CLEAN.read_bytes(), "a.pdf")
    assert first.kind == "model_down" and first.path
    services.llm.extractions.append(httpx.ConnectError("refused"))
    assert investigate_saved(services, first.path, "a.pdf").kind == "model_down"


# --- the page ---------------------------------------------------------------------------


def pdf_bytes(pages: int, password: str = "") -> bytes:
    doc = pymupdf.open()
    for n in range(pages):
        doc.new_page().insert_text((72, 72), f"Invoice page {n + 1}")
    options = {}
    if password:
        options = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": password}
    try:
        return doc.tobytes(**options)
    finally:
        doc.close()


def upload_bytes(app, data: bytes, name: str):
    app.file_uploader(key="upload").upload(name, data, "application/pdf")
    app.run()
    app.button(key="investigate").click().run()
    assert not app.exception, app.exception
    return app


def retry_buttons(app) -> list:
    return [b for b in app.button if b.key == "retry"]


def test_failed_extraction_then_try_again(page_with):
    app, services = page_with(PipelineLLM(extractions=[invalid(), invalid(), invalid(), EXTRACTED]))
    upload_and_go(app, CLEAN)
    assert "could not read the invoice fields" in text_of(app)
    assert "kept in the History" in " ".join(c.value for c in app.caption)
    [button] = retry_buttons(app)
    button.click().run()
    assert not app.exception, app.exception
    assert "could not read the invoice fields" not in text_of(app)
    assert "Final decision" in text_of(app) or "A person must review it" in text_of(app)
    assert retry_buttons(app) == []
    statuses = sorted(r["status"] for r in runs(services))
    assert len(statuses) == 2 and "error" in statuses
    assert (
        app.session_state["run_id"]
        != next(r for r in runs(services) if r["status"] == "error")["id"]
    )


def test_model_down_on_the_page_shows_the_command(page_with):
    app, _ = page_with(PipelineLLM(extractions=[httpx.ConnectError("refused")]))
    upload_and_go(app, CLEAN)
    assert "The local model is not running." in text_of(app)
    assert [c.value for c in app.code] == ["ollama serve"]
    assert len(retry_buttons(app)) == 1


def test_model_not_installed_on_the_page(page_with):
    from ollama import ResponseError

    error = ResponseError(f'model "{settings.ollama_model}" not found', 404)
    app, _ = page_with(PipelineLLM(extractions=[error]))
    upload_and_go(app, CLEAN)
    assert f"The model {settings.ollama_model} is not installed." in text_of(app)
    assert [c.value for c in app.code] == [f"ollama pull {settings.ollama_model}"]


@pytest.mark.parametrize(
    ("data", "words"),
    [
        (pdf_bytes(6), "too many pages (6; at most 5)"),
        (pdf_bytes(1, password="secret"), "the PDF is password protected"),
    ],
    ids=["six-pages", "encrypted"],
)
def test_refused_pdfs_on_the_page(page_with, data, words):
    app, services = page_with(PipelineLLM(extractions=[]))
    upload_bytes(app, data, "x.pdf")
    assert words in text_of(app)
    assert retry_buttons(app) == []  # the same file would be refused again
    # the PDF reader refuses it inside the run, so the run is kept with the reason
    [run] = runs(services)
    assert run["status"] == "error" and run["error"].startswith("PdfReadError")


def test_a_scanned_pdf_offers_no_retry(page_with):
    app, _ = page_with(PipelineLLM(extractions=[]))
    upload_and_go(app, SCANNED)
    assert OCR in text_of(app)
    assert retry_buttons(app) == []
