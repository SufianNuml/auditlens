import json
from decimal import Decimal
from pathlib import Path

import pytest

from auditlens.reader.pdf import extract_text, looks_scanned
from auditlens.reader.validators import (
    appears_in_text,
    conflicting_amounts,
    labelled_amounts,
    missing_fields,
    ungrounded_amounts,
)
from auditlens.schemas import Invoice, LineItem


def full_invoice(**changes) -> Invoice:
    data = {
        "supplier_name": "ABC Trading LLC",
        "supplier_trn": "100123456700003",
        "invoice_number": "INV-1",
        "invoice_date": "2026-12-15",
        "line_items": [
            LineItem(description="Laptop", quantity=1, unit_price=19000, line_total=19000)
        ],
        "subtotal": "19000.00",
        "vat_rate": "5",
        "vat_amount": "950.00",
        "total": "19950.00",
    }
    return Invoice.model_validate({**data, **changes})


def test_complete_invoice_has_nothing_missing():
    assert missing_fields(full_invoice()) == []


def test_missing_trn_is_reported():
    inv = Invoice(supplier_name="ABC Trading LLC", invoice_number="INV-1")
    assert "supplier_trn" in missing_fields(inv)


def test_empty_invoice_reports_every_required_field():
    assert missing_fields(Invoice()) == [
        "supplier_name",
        "supplier_trn",
        "invoice_number",
        "invoice_date",
        "subtotal",
        "vat_amount",
        "total",
        "line_items",
    ]


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_blank_text_counts_as_missing(blank):
    assert missing_fields(full_invoice(invoice_number=blank)) == ["invoice_number"]


@pytest.mark.parametrize("trn", ["12345", "1001234567000031", "10012345670000X"])
def test_badly_formed_trn_is_reported(trn):
    assert missing_fields(full_invoice(supplier_trn=trn)) == ["supplier_trn_invalid_format"]


@pytest.mark.parametrize(
    ("value", "text", "expected"),
    [
        ("19000", "Total 19000.00", True),
        ("19000.0", "Total 19000.00", True),
        ("19000.00", "Total 19000", True),
        ("340.5", "VAT 340.50", True),
        ("1200", "VAT 1200.50", False),  # a different amount
        ("1200", "VAT 11200.00", False),  # part of a longer number
        ("1200", "nothing here", False),
    ],
)
def test_appears_in_text(value, text, expected):
    assert appears_in_text(Decimal(value), text) is expected


@pytest.mark.parametrize(
    "text",
    ["19,000.00 950.00 19,950.00", "19000.00 950.00 19950.00"],
)
def test_amounts_are_grounded_with_or_without_commas(text):
    assert ungrounded_amounts(full_invoice(), text) == []


def test_amount_the_model_changed_is_reported():
    text = "Subtotal 19,000.00  VAT 1,200.00  Total 20,200.00"
    assert ungrounded_amounts(full_invoice(), text) == ["vat_amount", "total"]


def test_missing_amount_is_not_called_ungrounded():
    inv = full_invoice(total=None)
    assert ungrounded_amounts(inv, "19000.00 950.00") == []


# --- amounts stated twice (Phase 11, scenario 6) -----------------------------------------

DATA = Path(__file__).resolve().parents[1] / "data"
INVOICE = """VAT Invoice
Tax Registration Number: 100123456700003
1. LED monitor - 3 pcs @ 600.00 = 1,800.00
Sub-total: 1,800.00
VAT @ 5%: 340.00
Total Amount (AED): 2,140.00"""
FOOTER = (
    "Corrected amounts after credit note CN-0912: VAT @ 5%: 90.00 | Total Amount (AED): 1,890.00."
)


def test_each_amount_is_read_after_its_own_label():
    assert labelled_amounts(INVOICE) == {
        "subtotal": [Decimal("1800.00")],  # "Sub-total" is not a total
        "vat_amount": [Decimal("340.00")],  # not the 5 of "5%", not the TRN
        "total": [Decimal("2140.00")],
    }


def test_a_second_total_in_a_footer_is_a_conflict():
    assert conflicting_amounts(INVOICE + "\n" + FOOTER) == [
        "vat_amount: 90.00 / 340.00",
        "total: 1890.00 / 2140.00",
    ]


def test_two_labels_on_one_line_keep_their_own_amounts():
    found = labelled_amounts("VAT @ 5%: 90.00 | Total Amount (AED): 1,890.00")
    assert found["vat_amount"] == [Decimal("90.00")] and found["total"] == [Decimal("1890.00")]


def test_the_same_total_written_twice_is_not_a_conflict():
    assert conflicting_amounts("Total: 2,140.00\nAmount due: 2140.00") == []


@pytest.mark.parametrize(
    "text",
    ["Grand Total: 100.00\nBalance due: 90.00", "Amount payable: 1,000.00\nTOTAL 1,100.00"],
)
def test_other_names_for_the_total_count(text):
    assert conflicting_amounts(text)[0].startswith("total: ")


def test_no_dev_invoice_states_two_amounts():
    """No false alarm on the real layouts (dev split; the test split is not used)."""
    for label in sorted((DATA / "labels").glob("*.json")):
        meta = json.loads(label.read_text("utf-8"))
        pdf = str(DATA / "invoices" / meta["file"])
        if meta["split"] != "dev":
            continue
        text = extract_text(pdf)
        if not looks_scanned(pdf, text):
            assert conflicting_amounts(text) == [], meta["file"]


def test_a_label_without_an_amount_does_not_take_the_next_one():
    found = labelled_amounts("VAT: exempt | Total: 500.00")
    assert found["vat_amount"] == [] and found["total"] == [Decimal("500.00")]
