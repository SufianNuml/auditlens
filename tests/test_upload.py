"""Upload hardening: size and type checks, random storage names, safe display names."""

from pathlib import Path

import pytest

from auditlens.reader.pdf import PdfReadError, extract_text
from auditlens.reader.upload import (
    StoredUpload,
    UploadRejected,
    display_name,
    save_upload,
    validate_upload,
)

MB = 1024 * 1024
DEV_PDF = Path("data/invoices/inv_01_clean.pdf")  # dev split


def write(tmp_path, data: bytes, name="f.pdf") -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


# --- validate_upload: a file on disk -------------------------------------------------


def test_real_dev_invoice_is_accepted():
    validate_upload(DEV_PDF, max_mb=10)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "empty"),
        (b"MZ\x90\x00" + b"\x00" * 100, "not a PDF"),  # a Windows .exe renamed to .pdf
        (b"<html><script>alert(1)</script>", "not a PDF"),
        (b"PK\x03\x04 zip or docx", "not a PDF"),
        (b" %PDF-1.7 leading space", "not a PDF"),
        (b"%PDF", "not a PDF"),  # cut short
        (b"x%PDF-1.7", "not a PDF"),  # magic not at the start
        (b"%pdf-1.7", "not a PDF"),
    ],
)
def test_bad_files_are_rejected(tmp_path, data, message):
    with pytest.raises(UploadRejected, match=message):
        validate_upload(write(tmp_path, data), max_mb=1)


def test_size_limit_is_inclusive(tmp_path):
    validate_upload(write(tmp_path, b"%PDF-" + b"0" * (MB - 5)), max_mb=1)
    with pytest.raises(UploadRejected, match="too large"):
        validate_upload(write(tmp_path, b"%PDF-" + b"0" * (MB - 4)), max_mb=1)


def test_size_is_checked_before_the_content(tmp_path):
    with pytest.raises(UploadRejected, match="too large"):
        validate_upload(write(tmp_path, b"MZ" + b"0" * MB), max_mb=1)


# --- save_upload: bytes from the browser ------------------------------------------------


def test_saved_under_a_random_name_in_the_upload_folder(tmp_path):
    data = DEV_PDF.read_bytes()
    stored = save_upload(data, "inv_01_clean.pdf", folder=tmp_path, max_mb=10)
    assert isinstance(stored, StoredUpload)
    assert stored.path.parent == tmp_path
    assert len(stored.path.stem) == 32 and int(stored.path.stem, 16) >= 0  # uuid4 hex
    assert stored.path.suffix == ".pdf"
    assert stored.path.read_bytes() == data
    assert stored.display_name == "inv_01_clean.pdf" and stored.size == len(data)
    assert extract_text(str(stored.path))  # the stored file is readable as before


@pytest.mark.parametrize(
    "name",
    [
        "../../src/auditlens/config.py",
        "..\\..\\Windows\\System32\\evil.pdf",
        "C:\\Users\\x\\Desktop\\inv.pdf",
        "/etc/passwd",
        "con.pdf",
        "a" * 300 + ".pdf",
        "",
        None,
    ],
)
def test_the_uploaded_name_never_decides_where_the_file_goes(tmp_path, name):
    stored = save_upload(b"%PDF-1.7 test", name, folder=tmp_path / "up", max_mb=1)
    assert stored.path.parent == tmp_path / "up"
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == [stored.path.name]


def test_same_name_twice_gives_two_files(tmp_path):
    a = save_upload(b"%PDF-1", "inv.pdf", folder=tmp_path, max_mb=1)
    b = save_upload(b"%PDF-2", "inv.pdf", folder=tmp_path, max_mb=1)
    assert a.path != b.path
    assert a.path.read_bytes() == b"%PDF-1" and b.path.read_bytes() == b"%PDF-2"


@pytest.mark.parametrize(
    ("data", "message"),
    [(b"", "empty"), (b"MZ", "not a PDF"), (b"%PDF-" + b"0" * MB, "too large")],
)
def test_rejected_upload_writes_nothing(tmp_path, data, message):
    with pytest.raises(UploadRejected, match=message):
        save_upload(data, "x.pdf", folder=tmp_path / "up", max_mb=1)
    assert not (tmp_path / "up").exists()


def test_a_pdf_that_passes_upload_still_meets_the_reader_checks(tmp_path):
    """The magic-bytes check is only the first gate: a file that starts with %PDF- but is
    broken is still refused by extract_text."""
    stored = save_upload(b"%PDF-1.7 not really a pdf", "x.pdf", folder=tmp_path, max_mb=1)
    with pytest.raises(PdfReadError):
        extract_text(str(stored.path))


# --- display_name -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("original", "shown"),
    [
        ("invoice.pdf", "invoice.pdf"),
        ("../../secret/invoice.pdf", "invoice.pdf"),
        ("C:\\Users\\x\\invoice.pdf", "invoice.pdf"),
        ("inv\u202efdp.exe", "invfdp.exe"),  # right-to-left override removed
        ("inv\n\rice\t.pdf", "invice.pdf"),
        ("a\u200bb.pdf", "ab.pdf"),
        ("  many   spaces  .pdf", "many spaces .pdf"),
        ("..", "upload.pdf"),
        ("", "upload.pdf"),
        (None, "upload.pdf"),
        ("فاتورة.pdf", "فاتورة.pdf"),  # Arabic names are kept
    ],
)
def test_display_name_is_harmless_text(original, shown):
    assert display_name(original) == shown


def test_display_name_is_limited_in_length():
    assert len(display_name("x" * 500 + ".pdf")) == 100


def test_an_existing_file_is_never_overwritten(tmp_path, monkeypatch):
    """Even if a random name ever repeated, the old upload is kept."""
    import uuid

    fixed = uuid.UUID(int=1)
    monkeypatch.setattr("auditlens.reader.upload.uuid.uuid4", lambda: fixed)
    first = save_upload(b"%PDF-first", "a.pdf", folder=tmp_path, max_mb=1)
    with pytest.raises(FileExistsError):
        save_upload(b"%PDF-second", "b.pdf", folder=tmp_path, max_mb=1)
    assert first.path.read_bytes() == b"%PDF-first"
