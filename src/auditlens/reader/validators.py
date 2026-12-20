"""Pre-flight checks that run after extraction and before the agent. Plain Python, no AI."""

import re
from decimal import Decimal

from auditlens.schemas import Invoice

TRN_PATTERN = re.compile(r"[0-9]{15}")
REQUIRED = [
    "supplier_name",
    "supplier_trn",
    "invoice_number",
    "invoice_date",
    "subtotal",
    "vat_amount",
    "total",
]


def is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def missing_fields(inv: Invoice) -> list[str]:
    missing = [name for name in REQUIRED if is_blank(getattr(inv, name))]
    if not inv.line_items:
        missing.append("line_items")
    if not is_blank(inv.supplier_trn) and not TRN_PATTERN.fullmatch(inv.supplier_trn):
        missing.append("supplier_trn_invalid_format")
    return missing


def appears_in_text(value: Decimal, flat_text: str) -> bool:
    """True if the whole number is in the text: 1200 does not match 1200.50 or 11200."""
    candidates = {f"{value:.2f}", f"{value.normalize():f}"}
    return any(re.search(rf"(?<![\d.]){re.escape(c)}(?!\d|\.\d)", flat_text) for c in candidates)


def ungrounded_amounts(inv: Invoice, text: str) -> list[str]:
    """Amounts the LLM extracted that do not literally appear in the PDF text."""
    flat = text.replace(",", "")
    bad = []
    for name in ("subtotal", "vat_amount", "total"):
        value = getattr(inv, name)
        if value is not None and not appears_in_text(value, flat):
            bad.append(name)
    return bad
