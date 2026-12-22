"""Tool 1: check the arithmetic of an invoice. Plain Python, no AI."""

from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel

from auditlens.config import settings
from auditlens.schemas import Invoice

CENT = Decimal("0.01")


class CalcReport(BaseModel):
    """Result of the arithmetic check."""

    passed: bool  # no issue found; also look at not_checked before trusting it
    issues: list[str]
    not_checked: list[str]


def money(x: Decimal) -> Decimal:
    """Round to cents, half up."""
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def plain(x: Decimal) -> str:
    """5.0 -> "5", 2.50 -> "2.5"."""
    return f"{x.normalize():f}"


def check_calculations(
    inv: Invoice,
    tol: Decimal = settings.calc_tolerance,
    standard_vat_rate: Decimal = settings.vat_rate,
) -> CalcReport:
    """Check line totals, subtotal, VAT rate, VAT and total within tol; what cannot be checked goes in not_checked."""
    issues: list[str] = []
    not_checked: list[str] = []

    for n, li in enumerate(inv.line_items, start=1):
        expected = money(li.quantity * li.unit_price)
        if abs(expected - li.line_total) > tol:
            issues.append(
                f"line {n}: {plain(li.quantity)} x {money(li.unit_price)} = {expected}, "
                f"invoice shows {money(li.line_total)}"
            )
    if not inv.line_items:
        not_checked.append("line_items")

    if inv.line_items and inv.subtotal is not None:
        items_sum = sum((li.line_total for li in inv.line_items), Decimal(0))
        if abs(items_sum - inv.subtotal) > tol:
            issues.append(
                f"line totals add up to {money(items_sum)}, "
                f"subtotal shows {money(inv.subtotal)}"
            )
    else:
        not_checked.append("subtotal")

    if inv.vat_rate is None:
        not_checked.append("vat_rate")
    elif inv.vat_rate != standard_vat_rate:
        issues.append(
            f"VAT rate is {plain(inv.vat_rate)}%, the standard rate is {plain(standard_vat_rate)}%"
        )

    if inv.subtotal is not None and inv.vat_amount is not None:
        # with no printed rate, the amount is still checked against the standard rate
        rate = standard_vat_rate if inv.vat_rate is None else inv.vat_rate
        expected = money(inv.subtotal * rate / 100)
        if abs(expected - inv.vat_amount) > tol:
            issues.append(
                f"VAT at {plain(rate)}% of {money(inv.subtotal)} should be {expected}, "
                f"invoice shows {money(inv.vat_amount)}"
            )
    else:
        not_checked.append("vat_amount")

    if None not in (inv.subtotal, inv.vat_amount, inv.total):
        expected = inv.subtotal + inv.vat_amount
        if abs(expected - inv.total) > tol:
            issues.append(
                f"subtotal + VAT = {money(expected)}, invoice total shows {money(inv.total)}"
            )
    else:
        not_checked.append("total")

    return CalcReport(passed=not issues, issues=issues, not_checked=not_checked)
