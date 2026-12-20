import sys
from pathlib import Path

import pytest

from auditlens.db.repo import connect, init_db, insert_invoice
from auditlens.labels import load_labels
from auditlens.reader.pdf import sha256_file
from auditlens.schemas import Invoice
from auditlens.tools.duplicates import find_duplicates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from seed_db import seed


def invoice(**changes) -> Invoice:
    data = {
        "supplier_name": "ABC Trading LLC",
        "supplier_trn": "100123456700003",
        "invoice_number": "INV-1025",
        "invoice_date": "2026-12-15",
        "total": "5145.00",
    }
    return Invoice.model_validate({**data, **changes})


@pytest.fixture
def ro(tmp_path):
    """A read-only connection to a database that holds one invoice."""
    path = str(tmp_path / "t.db")
    init_db(path)
    conn = connect(path)
    insert_invoice(conn, invoice(), "cleared", "hash1")
    conn.close()
    conn = connect(path, read_only=True)
    yield conn
    conn.close()


OTHER = {"invoice_number": "INV-9", "invoice_date": "2026-01-01", "total": 1}


@pytest.mark.parametrize(
    ("changes", "file_hash", "reason"),
    [
        # the same file is found even when everything was read differently
        ({"supplier_name": "X", "supplier_trn": None, **OTHER}, "hash1", "same_file"),
        # every level matches: only the strongest is reported
        ({}, "hash1", "same_file"),
        ({}, "new", "same_supplier_and_number"),
        ({**OTHER, "invoice_number": "inv 1025"}, "new", "same_supplier_and_number"),
        (
            {**OTHER, "invoice_number": "INV-1025", "supplier_name": "abc trading, L.L.C."},
            "new",
            "same_supplier_and_number",
        ),
        ({"supplier_name": "ABC Trdng"}, "new", "same_supplier_and_number"),  # same TRN
        ({"supplier_trn": None}, "new", "same_supplier_and_number"),  # same name
        ({"invoice_number": "INV-2000"}, "new", "same_supplier_total_date"),
        ({"invoice_number": "INV-2000", "total": 5145}, "new", "same_supplier_total_date"),
    ],
)
def test_duplicate_is_found_once_with_the_strongest_reason(ro, changes, file_hash, reason):
    report = find_duplicates(ro, invoice(**changes), file_hash)
    assert [m.reason for m in report.matches] == [reason]
    assert report.matches[0].invoice_number == "INV-1025"
    assert report.not_checked == []


@pytest.mark.parametrize(
    "changes",
    [
        {"supplier_name": "Other Co", "supplier_trn": "999999999999999"},
        {"invoice_number": "INV-2000", "total": "5145.01"},
        {"invoice_number": "INV-2000", "invoice_date": "2026-12-16"},
    ],
)
def test_different_invoice_is_not_a_duplicate(ro, changes):
    report = find_duplicates(ro, invoice(**changes), "new")
    assert report.matches == []


def test_missing_number_still_matches_on_total_and_date(ro):
    report = find_duplicates(ro, invoice(invoice_number=None), "new")
    assert [m.reason for m in report.matches] == ["same_supplier_total_date"]
    assert report.not_checked == ["same_supplier_and_number"]


@pytest.mark.parametrize(
    ("changes", "not_checked"),
    [
        ({"invoice_number": "---"}, ["same_supplier_and_number"]),
        ({"total": None}, ["same_supplier_total_date"]),
        ({"invoice_date": None}, ["same_supplier_total_date"]),
        (
            {"supplier_name": " ", "supplier_trn": None},
            ["same_supplier_and_number", "same_supplier_total_date"],
        ),
    ],
)
def test_levels_that_could_not_run_are_listed(ro, changes, not_checked):
    assert find_duplicates(ro, invoice(**changes), "new").not_checked == not_checked


def test_two_invoices_without_a_supplier_trn_do_not_match(tmp_path):
    path = str(tmp_path / "t.db")
    init_db(path)
    conn = connect(path)
    insert_invoice(conn, invoice(supplier_trn=None), "cleared")
    other = invoice(supplier_name="Other Co", supplier_trn=None)
    assert find_duplicates(conn, other, "new").matches == []
    conn.close()


def test_only_the_planned_duplicates_are_found_in_the_dataset(tmp_path):
    path = str(tmp_path / "seed.db")
    seed(path)
    conn = connect(path, read_only=True)
    reasons = {}
    for lb in load_labels(ROOT / "data" / "labels"):
        inv = Invoice(**lb.expected_fields.model_dump()) if lb.expected_fields else Invoice()
        file_hash = sha256_file(str(ROOT / "data" / "invoices" / lb.file))
        for match in find_duplicates(conn, inv, file_hash).matches:
            reasons[lb.file[:6]] = (match.invoice_number, match.reason)
    conn.close()
    assert reasons == {
        "inv_10": ("INV-1631", "same_file"),
        "inv_11": ("INV-3310", "same_supplier_and_number"),
    }
