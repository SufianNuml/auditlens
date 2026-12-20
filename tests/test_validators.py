from decimal import Decimal

import pytest

from auditlens.reader.validators import appears_in_text, missing_fields, ungrounded_amounts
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
