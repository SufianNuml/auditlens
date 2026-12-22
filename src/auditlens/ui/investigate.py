"""What the Investigate page does with an uploaded file, without Streamlit (testable).

    bytes -> size and %PDF- checks -> same file seen before? -> save as <uuid>.pdf
          -> Pipeline.run (live steps through on_stage / on_entry)

An identical file (same SHA-256) that was already investigated stops here, before any
model call and before it is saved again. It is recorded as its own run that points to the
original (Pipeline.record_same_file). A run that ended in an error does not count: the
file may be tried again.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from auditlens.config import settings
from auditlens.pipeline import DROPPED, UNREACHABLE, RunResult
from auditlens.reader.upload import (
    PDF_MAGIC,
    UploadRejected,
    check_bytes,
    display_name,
    save_upload,
)
from auditlens.ui.services import Services

MODEL_DOWN = (
    f"The local model at {settings.ollama_base_url} cannot be reached. Start it with: ollama serve"
)


@dataclass
class Outcome:
    """What happened to one upload on the Investigate page."""

    kind: Literal["rejected", "duplicate", "model_down", "done"]
    message: str = ""
    result: RunResult | None = None
    earlier: dict | None = None  # the earlier run of the same file (kind "duplicate")
    path: str | None = None  # the saved file, for a retry
    display_name: str | None = None
    dropped: bool = False  # model_down: Ollama stopped while answering


def file_hash(data: bytes) -> str:
    """The same SHA-256 the pipeline stores (reader.pdf.sha256_file)."""
    return hashlib.sha256(data).hexdigest()


def investigate_upload(
    services: Services,
    data: bytes,
    name: str | None,
    on_stage: Callable[[str], None] | None = None,
    on_entry: Callable[[dict], None] | None = None,
) -> Outcome:
    """Check, save and investigate an upload; stop early for a refused file or one investigated before."""
    try:
        check_bytes(data[: len(PDF_MAGIC)], len(data), settings.max_upload_mb)
    except UploadRejected as exc:
        return Outcome("rejected", str(exc))  # nothing saved, no run created

    digest = file_hash(data)
    pipeline = services.pipeline()
    if (earlier := pipeline.original_run(digest)) is not None:
        result = pipeline.record_same_file(display_name(name), digest, earlier)
        return Outcome(
            "duplicate", "This exact file was investigated before.", result=result, earlier=earlier
        )

    stored = save_upload(data, name, services.upload_dir)
    return investigate_saved(services, str(stored.path), stored.display_name, on_stage, on_entry)


def investigate_saved(
    services: Services,
    path: str,
    display_name: str,
    on_stage: Callable[[str], None] | None = None,
    on_entry: Callable[[dict], None] | None = None,
) -> Outcome:
    """Investigate a file already saved by investigate_upload: the first try, and any
    retry after a failure (a new run each time; the failed run stays in the history)."""
    pipeline = services.pipeline(on_entry=on_entry, on_stage=on_stage)
    kept = {"path": path, "display_name": display_name}
    try:
        result = pipeline.run(path, display_name)
    except UploadRejected as exc:  # checked again on the saved file
        return Outcome("rejected", str(exc), **kept)
    except DROPPED:
        return Outcome("model_down", MODEL_DOWN, dropped=True, **kept)
    except UNREACHABLE:
        return Outcome("model_down", MODEL_DOWN, **kept)
    return Outcome("done", result=result, **kept)
