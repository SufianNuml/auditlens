import pytest
from pydantic import ValidationError

from auditlens.labels import Label

GOOD = {
    "file": "inv_07_calculation_error.pdf",
    "split": "test",
    "scenario": "calculation_error",
    "expected_fields": {
        "supplier_name": "Gulf Tech Trading LLC",
        "supplier_trn": "100123456700003",
        "invoice_number": "INV-1025",
        "invoice_date": "2026-12-15",
        "subtotal": "19000.00",
        "vat_rate": "5",
        "vat_amount": "1200.00",
        "total": "20200.00",
    },
    "expected_recommendation": "flag",
    "must_call_tools": ["verify_calculations"],
    "must_not_call_tools": ["draft_supplier_query"],
    "notes": "VAT should be 950.00 at 5%; total should be 19950.00",
}


def test_good_label_parses():
    label = Label.model_validate(GOOD)
    assert str(label.expected_fields.total) == "20200.00"


def test_float_money_is_rejected():
    bad = {**GOOD, "expected_fields": {**GOOD["expected_fields"], "total": 20200.0}}
    with pytest.raises(ValidationError):
        Label.model_validate(bad)


def test_tool_in_both_lists_is_rejected():
    bad = {**GOOD, "must_not_call_tools": ["verify_calculations"]}
    with pytest.raises(ValidationError):
        Label.model_validate(bad)


def test_needs_ocr_only_for_scanned():
    bad = {**GOOD, "expected_recommendation": "needs_ocr"}
    with pytest.raises(ValidationError):
        Label.model_validate(bad)


def test_scanned_label_is_valid():
    scanned = {
        "file": "inv_14_scanned.pdf",
        "split": "dev",
        "scenario": "scanned",
        "expected_fields": None,
        "expected_recommendation": "needs_ocr",
        "must_call_tools": [],
        "must_not_call_tools": [
            "verify_calculations",
            "search_duplicates",
            "get_supplier_history",
            "draft_supplier_query",
        ],
    }
    assert Label.model_validate(scanned).scenario == "scanned"
