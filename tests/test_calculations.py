from decimal import Decimal

import pytest

from auditlens.schemas import Invoice
from auditlens.tools.calculations import check_calculations


def line(quantity, unit_price, line_total) -> dict:
    return {
        "description": "Item",
        "quantity": quantity,
        "unit_price": unit_price,
        "line_total": line_total,
    }


def invoice(**changes) -> Invoice:
    """Two lines, 5% VAT, everything correct."""
    data = {
        "line_items": [line(2, 1450, 2900), line(3, 1300, 3900)],
        "subtotal": 6800,
        "vat_rate": 5,
        "vat_amount": 340,
        "total": 7140,
    }
    return Invoice.model_validate({**data, **changes})


def test_correct_invoice_passes():
    report = check_calculations(invoice())
    assert report.passed
    assert report.issues == []
    assert report.not_checked == []


@pytest.mark.parametrize(
    ("changes", "issue"),
    [
        (
            {"vat_amount": 590, "total": 7390},
            "VAT at 5% of 6800.00 should be 340.00, invoice shows 590.00",
        ),
        ({"total": 7640}, "subtotal + VAT = 7140.00, invoice total shows 7640.00"),
        (
            {
                "line_items": [line(2, 1450, 2900), line(3, 1300, 4200)],
                "subtotal": 7100,
                "vat_amount": 355,
                "total": 7455,
            },
            "line 2: 3 x 1300.00 = 3900.00, invoice shows 4200.00",
        ),
        (
            {"subtotal": 7000, "vat_amount": 350, "total": 7350},
            "line totals add up to 6800.00, subtotal shows 7000.00",
        ),
        # the maths follows the printed rate, but the rate itself is wrong
        (
            {"vat_rate": 15, "vat_amount": 1020, "total": 7820},
            "VAT rate is 15%, the standard rate is 5%",
        ),
        (
            {"vat_rate": 0, "vat_amount": 0, "total": 6800},
            "VAT rate is 0%, the standard rate is 5%",
        ),
        # no printed rate: the amount is compared with the standard rate
        (
            {"vat_rate": None, "vat_amount": 1020, "total": 7820},
            "VAT at 5% of 6800.00 should be 340.00, invoice shows 1020.00",
        ),
    ],
)
def test_one_error_gives_exactly_one_issue(changes, issue):
    report = check_calculations(invoice(**changes))
    assert not report.passed
    assert report.issues == [issue]


def test_every_error_is_reported():
    report = check_calculations(invoice(subtotal=7000, vat_amount=999, total=1))
    assert len(report.issues) == 3


@pytest.mark.parametrize(
    ("changes", "not_checked"),
    [
        ({"line_items": []}, ["line_items", "subtotal"]),
        ({"subtotal": None}, ["subtotal", "vat_amount", "total"]),
        ({"vat_rate": None}, ["vat_rate"]),
        ({"vat_amount": None}, ["vat_amount", "total"]),
        ({"total": None}, ["total"]),
    ],
)
def test_missing_values_are_listed_not_hidden(changes, not_checked):
    report = check_calculations(invoice(**changes))
    assert report.issues == []
    assert report.not_checked == not_checked


@pytest.mark.parametrize(
    ("vat_amount", "passed"),
    [("0.51", True), ("0.50", True), ("0.52", True), ("0.49", False), ("0.53", False)],
)
def test_rounding_and_tolerance(vat_amount, passed):
    """5% of 10.10 is 0.505, which rounds to 0.51. A difference of 0.01 is allowed."""
    vat = Decimal(vat_amount)
    inv = invoice(
        line_items=[line(1, "10.10", "10.10")],
        subtotal="10.10",
        vat_amount=vat,
        total=Decimal("10.10") + vat,
    )
    assert check_calculations(inv).passed is passed


def test_fractional_quantity():
    inv = invoice(
        line_items=[line("2.5", "99.99", "249.98")],
        subtotal="249.98",
        vat_amount="12.50",
        total="262.48",
    )
    assert check_calculations(inv).passed
