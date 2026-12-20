"""Read an invoice PDF: file hash, text, and scanned-PDF detection. No AI here."""

import hashlib

import pymupdf


class PdfReadError(Exception):
    """The file cannot be read as an invoice PDF."""


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_text(path: str, max_pages: int = 5) -> str:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise PdfReadError(f"cannot open PDF: {exc}") from exc
    with doc:
        if not doc.is_pdf:
            raise PdfReadError("not a PDF file")
        if doc.needs_pass:
            raise PdfReadError("PDF is password-protected")
        if doc.page_count == 0 or doc.page_count > max_pages:
            raise PdfReadError(f"unsupported page count: {doc.page_count}")
        try:
            return "\n".join(page.get_text("text") for page in doc).strip()
        except Exception as exc:
            raise PdfReadError(f"cannot read PDF text: {exc}") from exc


def is_probably_scanned(text: str, min_chars: int = 50) -> bool:
    """True when there is too little text to be a real invoice. Never send this to the LLM."""
    return len(text.strip()) < min_chars
