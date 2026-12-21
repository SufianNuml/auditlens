import sys
from pathlib import Path

import pytest

from auditlens.db.repo import connect, init_db, insert_invoice
from auditlens.labels import load_labels
from auditlens.schemas import Invoice
from auditlens.tools.supplier_history import supplier_history

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from seed_db import seed

TRN = "100123456700003"


def invoice(**changes) -> Invoice:
    data = {"supplier_name": "ABC Trading LLC", "supplier_trn": TRN}
    return Invoice.model_validate({**data, **changes})


@pytest.fixture
def ro(tmp_path):
    """ABC Trading: three invoices, one flagged, one without total or date."""
    path = str(tmp_path / "t.db")
    init_db(path)
    conn = connect(path)
    insert_invoice(
        conn, invoice(invoice_number="1", invoice_date="2026-03-01", total=100), "cleared"
    )
    insert_invoice(
        conn, invoice(invoice_number="2", invoice_date="2026-05-01", total=201), "flagged"
    )
    insert_invoice(conn, invoice(invoice_number="3"), "cleared")
    conn.close()
    conn = connect(path, read_only=True)
    yield conn
    conn.close()


def test_known_supplier(ro):
    h = supplier_history(ro, invoice())
    assert not h.is_new_supplier
    assert (h.matched_by, h.name_on_record, h.trn_matches) == ("name", "ABC Trading LLC", True)
    assert (h.invoice_count, h.times_flagged) == (3, 1)
    assert (h.first_seen, h.last_invoice_date) == (
        ro.execute("SELECT first_seen FROM suppliers").fetchone()[0],
        "2026-05-01",
    )
    assert h.average_total == "150.50"  # missing totals are left out, not counted as 0


def test_new_supplier_is_a_normal_answer(ro):
    h = supplier_history(ro, invoice(supplier_name="New Co", supplier_trn="999999999999999"))
    assert h.is_new_supplier
    assert (h.invoice_count, h.times_flagged) == (0, 0)
    assert None is h.matched_by is h.first_seen is h.average_total is h.trn_matches


def test_name_is_matched_like_the_database_does(ro):
    h = supplier_history(ro, invoice(supplier_name="abc trading, L.L.C."))
    assert (h.matched_by, h.invoice_count) == ("name", 3)


def test_known_name_with_a_different_trn_is_reported(ro):
    h = supplier_history(ro, invoice(supplier_trn="999999999999999"))
    assert (h.is_new_supplier, h.matched_by, h.trn_matches) == (False, "name", False)


def test_misread_name_is_found_by_trn(ro):
    h = supplier_history(ro, invoice(supplier_name="ABC Trdng"))
    assert (h.is_new_supplier, h.matched_by, h.name_on_record) == (False, "trn", "ABC Trading LLC")
    assert h.trn_matches


@pytest.mark.parametrize("changes", [{"supplier_trn": None}, {"supplier_trn": "  "}])
def test_missing_trn_cannot_be_compared(ro, changes):
    h = supplier_history(ro, invoice(**changes))
    assert (h.matched_by, h.trn_matches) == ("name", None)


def test_no_name_and_no_trn_is_a_new_supplier(ro):
    assert supplier_history(ro, Invoice()).is_new_supplier


def test_dataset_suppliers(tmp_path):
    path = str(tmp_path / "seed.db")
    seed(path)
    conn = connect(path, read_only=True)
    for lb in load_labels(ROOT / "data" / "labels"):
        if not lb.expected_fields:
            continue
        h = supplier_history(conn, Invoice(**lb.expected_fields.model_dump()))
        assert h.is_new_supplier == (lb.scenario == "suspicious_new_supplier"), lb.file
        if lb.scenario == "supplier_mismatch":
            assert (h.matched_by, h.trn_matches) == ("name", False), lb.file
            continue
        assert h.trn_matches is (
            None if h.is_new_supplier or lb.file.startswith("inv_08") else True
        )
    flagged = supplier_history(conn, Invoice(supplier_name="Al Majaz Logistics LLC"))
    assert (flagged.invoice_count, flagged.times_flagged) == (3, 2)
    conn.close()
