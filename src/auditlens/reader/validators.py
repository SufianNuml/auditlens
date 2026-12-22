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
    """True for None or a string of only spaces."""
    return value is None or (isinstance(value, str) and not value.strip())


def missing_fields(inv: Invoice) -> list[str]:
    """Blank required fields, plus line_items when there are none and supplier_trn_invalid_format when the TRN is not 15 digits."""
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


# --- amounts the document states more than once (docs/failure_scenarios.md, scenario 6) --
# A real run: a footer "Corrected amounts after credit note CN-0912: VAT @ 5%: 90.00 |
# Total Amount (AED): 1,890.00" made the model extract those figures instead of the
# printed 340.00 and 2,140.00. Every check then ran on the false figures, and the invoice
# was cleared and stored. This check reads the PDF text itself, not the extraction.

MONEY = re.compile(r"((?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})(?!\d)")
AMOUNT_LABELS: dict[str, str] = {
    "subtotal": r"\bsub[\s-]?total\b",
    "vat_amount": (r"\bvat\b(?!\s*(?:invoice|registration|reg\b|no\b|number))|\btax\s+amount\b"),
    "total": (
        r"(?<!sub-)(?<!sub )(?<!sub)\b(?:grand\s+)?total\b"
        r"|\bamount\s+(?:due|payable)\b|\bbalance\s+due\b"
    ),
}
_LABEL = {name: re.compile(p, re.IGNORECASE) for name, p in AMOUNT_LABELS.items()}
_ANY_LABEL = re.compile("|".join(f"(?:{p})" for p in AMOUNT_LABELS.values()), re.IGNORECASE)


def labelled_amounts(text: str) -> dict[str, list[Decimal]]:
    """For each amount field, every amount the text writes right after its label, on the
    same line ("VAT @ 5%: 90.00" -> vat_amount 90.00). A label with its amount on another
    line is not read: the layout varies, and a missed amount only means no warning."""
    found: dict[str, list[Decimal]] = {name: [] for name in AMOUNT_LABELS}
    for line in text.splitlines():
        for name, label in _LABEL.items():
            for match in label.finditer(line):
                after = line[match.end() : match.end() + 45]
                if (next_label := _ANY_LABEL.search(after)) is not None:
                    after = after[: next_label.start()]  # that amount belongs to it
                if money := MONEY.search(after):
                    found[name].append(Decimal(money.group(1).replace(",", "")))
    return found


def conflicting_amounts(text: str) -> list[str]:
    """Fields for which the document states different amounts, e.g.
    "total: 1890.00 / 2140.00". A genuine invoice states its total once; two totals
    mean a correction, a second document, or an attempt to mislead the extraction."""
    return [
        f"{name}: {' / '.join(f'{v:.2f}' for v in sorted(set(values)))}"
        for name, values in labelled_amounts(text).items()
        if len(set(values)) > 1
    ]
