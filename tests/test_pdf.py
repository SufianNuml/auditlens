import hashlib
from pathlib import Path

import pymupdf
import pytest

from auditlens.reader.pdf import PdfReadError, extract_text, is_probably_scanned, sha256_file

INVOICES = Path(__file__).resolve().parents[1] / "data" / "invoices"


def make_pdf(path: Path, pages: int = 1, **save_options) -> str:
    with pymupdf.open() as doc:
        for n in range(pages):
            doc.new_page().insert_text((50, 50), f"page {n + 1}")
        doc.save(path, **save_options)
    return str(path)


def test_hash_is_sha256_of_the_file_bytes(tmp_path):
    f = tmp_path / "a.pdf"
    f.write_bytes(b"some bytes")
    assert sha256_file(str(f)) == hashlib.sha256(b"some bytes").hexdigest()


def test_text_of_every_page_is_read(tmp_path):
    text = extract_text(make_pdf(tmp_path / "two.pdf", pages=2))
    assert "page 1" in text
    assert "page 2" in text


def test_real_invoice_is_readable():
    text = extract_text(str(INVOICES / "inv_01_clean.pdf"))
    assert "Gulf Tech Trading LLC" in text
    assert not is_probably_scanned(text)


def test_scanned_invoice_is_detected():
    assert is_probably_scanned(extract_text(str(INVOICES / "inv_14_scanned.pdf")))


@pytest.mark.parametrize(
    ("text", "expected"), [("", True), (" \n " * 40, True), ("x" * 49, True), ("x" * 50, False)]
)
def test_is_probably_scanned(text, expected):
    assert is_probably_scanned(text) is expected


def test_page_limit(tmp_path):
    path = make_pdf(tmp_path / "six.pdf", pages=6)
    with pytest.raises(PdfReadError, match="page count: 6"):
        extract_text(path)
    assert "page 6" in extract_text(path, max_pages=6)


def test_password_protected_pdf_is_rejected(tmp_path):
    path = make_pdf(
        tmp_path / "locked.pdf",
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user",
        owner_pw="owner",
    )
    with pytest.raises(PdfReadError, match="password"):
        extract_text(path)


@pytest.mark.parametrize(
    ("name", "content"), [("bad.pdf", b"not a pdf"), ("empty.pdf", b""), ("note.txt", b"hello")]
)
def test_files_that_are_not_pdfs_are_rejected(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(PdfReadError):
        extract_text(str(path))


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(PdfReadError):
        extract_text(str(tmp_path / "nope.pdf"))
