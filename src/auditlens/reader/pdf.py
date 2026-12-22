"""Read an invoice PDF: file hash, text, and scanned-PDF detection. No AI here."""

import hashlib

import pymupdf


class PdfReadError(Exception):
    """The file cannot be read as an invoice PDF."""


def sha256_file(path: str) -> str:
    """The SHA-256 of a file, read in 1 MB pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_text(path: str, max_pages: int = 5) -> str:
    """The text of all pages. Raises PdfReadError for a file that is not a readable PDF of 1 to max_pages pages."""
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


def image_only_pages(path: str, max_chars: int = 150, min_cover: float = 0.5) -> list[int]:
    """Page numbers (from 1) that are mostly a picture with little text: a scan.

    A scanner often adds a line of text, such as "Scanned by HP OfficeJet ... page 1 of
    1". That alone is more than 50 characters, so is_probably_scanned lets the scan
    through and the model gets only the footer (docs/failure_scenarios.md, scenario 2).
    The real invoices have 220 or more characters on a page and no page-sized image.
    """
    found = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            area = page.rect.width * page.rect.height
            covered = sum(
                (pymupdf.Rect(image["bbox"]) & page.rect).get_area()
                for image in page.get_image_info()
            )
            text = page.get_text("text").strip()
            if area and covered / area >= min_cover and len(text) < max_chars:
                found.append(number)
    return found


def looks_scanned(path: str, text: str) -> bool:
    """The one test the pipeline and scripts use: no usable text, or a scanned page.
    Such a file is stored as needs_ocr and the model never sees it."""
    return is_probably_scanned(text) or bool(image_only_pages(path))
