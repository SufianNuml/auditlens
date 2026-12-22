"""What the user sees when an investigation does not end in a report (testable).

Every failure gets a plain title, the detail, the fix if there is one, and whether
trying again can help. A retry is only offered where it can: a scanned PDF or a refused
file will fail the same way again.

| Situation                         | Shown                                             | Retry |
|-----------------------------------|---------------------------------------------------|-------|
| Refused upload (size, type, pages, password) | "File refused: <plain reason>"          | no    |
| Scanned PDF                       | "No readable text found. OCR is not supported in v1." | no |
| Ollama not reachable              | "The local model is not running" + ollama serve   | yes   |
| Model not installed               | + ollama pull <model>                              | yes   |
| Model too slow (timeout)          | the limit, and that a retry often works            | yes   |
| Extraction failed after retries   | the reason                                        | yes   |
| Anything else                     | the error                                         | yes   |
"""

import re
from dataclasses import dataclass

from auditlens.config import settings

OCR = "No readable text found. OCR is not supported in v1."


@dataclass(frozen=True)
class Failure:
    title: str
    detail: str = ""
    fix: str = ""  # a command or action that solves it
    retry: bool = False  # would trying the same file again help?


def refused(reason: str) -> Failure:
    """Plain words for the upload and PDF checks."""
    reason = reason.strip().rstrip(".")
    pages = re.fullmatch(r"unsupported page count: (\d+)", reason)
    if pages:
        count = int(pages.group(1))
        reason = "the PDF has no pages" if count == 0 else f"too many pages ({count}; at most 5)"
    elif reason == "PDF is password-protected":
        reason = "the PDF is password protected"
    return Failure(title=f"File refused: {reason}.")


def model_down() -> Failure:
    return Failure(
        title="The local model is not running.",
        detail="AuditLens needs Ollama on this machine to read invoices.",
        fix="ollama serve",
        retry=True,
    )


def from_error(error: str) -> Failure:
    """A run stored with status 'error'. error is 'ExceptionType: message'."""
    kind, _, message = error.partition(": ")
    if kind == "PdfReadError":
        return refused(message)
    if error == "model server unreachable":
        return model_down()
    if kind == "ResponseError" and "not found" in message:
        return Failure(
            title=f"The model {settings.ollama_model} is not installed.",
            fix=f"ollama pull {settings.ollama_model}",
            retry=True,
        )
    if "Timeout" in kind:
        return Failure(
            title="The model took too long to answer.",
            detail=(
                f"Each model call may take at most {settings.llm_timeout_s:.0f} seconds "
                "(LLM_TIMEOUT_S). On a busy or small GPU a second try often works."
            ),
            retry=True,
        )
    if kind == "ExtractionFailed":
        return Failure(
            title="The model could not read the invoice fields, even after retries.",
            detail=f"Last problem: {message}",
            retry=True,
        )
    return Failure(title="The investigation failed.", detail=error, retry=True)
