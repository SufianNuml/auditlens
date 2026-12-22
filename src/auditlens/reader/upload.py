"""Accept an uploaded file safely, before any PDF parsing or AI sees it.

Checks here: size (empty or over MAX_UPLOAD_MB) and the %PDF- magic bytes, so a renamed
.exe or .html is refused. Page count, password protection and unreadable PDFs are
checked later by extract_text (Phase 3).

The uploaded filename is NEVER used as a storage path: the file is saved as
<upload_dir>/<uuid>.pdf, and the original name is kept only as cleaned display text.
"""

import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path

from auditlens.config import settings

PDF_MAGIC = b"%PDF-"
MAX_NAME = 100  # longest display name kept


class UploadRejected(Exception):
    """The upload is refused. The message is safe to show to the user."""


@dataclass(frozen=True)
class StoredUpload:
    """An accepted upload: where it was saved and the name to show."""

    path: Path  # where the file is: <upload_dir>/<uuid>.pdf
    display_name: str  # the original name, cleaned; for showing only
    size: int


def check_bytes(head: bytes, size: int, max_mb: int) -> None:
    """Refuse a file that is empty, too large, or does not start with %PDF-."""
    if size == 0:
        raise UploadRejected("empty file")
    if size > max_mb * 1024 * 1024:
        raise UploadRejected(f"file too large (limit {max_mb} MB)")
    if head[: len(PDF_MAGIC)] != PDF_MAGIC:
        raise UploadRejected("not a PDF file")


def validate_upload(path: str | Path, max_mb: int = settings.max_upload_mb) -> None:
    """Refuse a file on disk that is empty, too large or not a PDF."""
    p = Path(path)
    with open(p, "rb") as fh:
        check_bytes(fh.read(len(PDF_MAGIC)), p.stat().st_size, max_mb)


def display_name(original: str | None) -> str:
    """The uploaded name as harmless display text: no folders, no control or
    direction-changing characters (e.g. U+202E, which can make 'fdp.exe' look like
    'exe.pdf'), limited length. Never use it as a path."""
    name = (original or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(c for c in name if not unicodedata.category(c).startswith("C"))
    name = " ".join(name.split())[:MAX_NAME]
    return name if name.strip(". ") else "upload.pdf"


def save_upload(
    data: bytes,
    original_name: str | None,
    folder: str | Path = settings.upload_dir,
    max_mb: int = settings.max_upload_mb,
) -> StoredUpload:
    """Check the bytes, then store them under a new random name. Nothing is written for a
    rejected upload."""
    check_bytes(data[: len(PDF_MAGIC)], len(data), max_mb)
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{uuid.uuid4().hex}.pdf"
    with open(path, "xb") as fh:  # "x": never overwrite an existing file
        fh.write(data)
    return StoredUpload(path=path, display_name=display_name(original_name), size=len(data))
