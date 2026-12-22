"""Tool 4: draft an email to the supplier. The only tool that uses the AI model.

It drafts text and nothing else. There is no send function anywhere in AuditLens.
"""

from typing import Literal, get_args

from pydantic import BaseModel

from auditlens.schemas import Invoice

IssueCode = Literal[
    "missing_trn",
    "invalid_trn",
    "missing_invoice_number",
    "missing_invoice_date",
    "missing_amounts",
    "calculation_mismatch",
    "possible_duplicate",
]

# Used as the template fallback, and to tell the model what to ask for.
FALLBACK: dict[str, str] = {
    "missing_trn": "Please provide your UAE Tax Registration Number (TRN).",
    "invalid_trn": "The TRN on the invoice is not 15 digits. Please confirm the correct TRN.",
    "missing_invoice_number": "Please confirm the invoice number.",
    "missing_invoice_date": "Please confirm the invoice date.",
    "missing_amounts": "Some amounts are missing from the invoice. Please send a complete copy.",
    "calculation_mismatch": "The amounts on the invoice do not reconcile. Please confirm them.",
    "possible_duplicate": "This invoice appears to have been submitted before. Please confirm.",
}
assert set(FALLBACK) == set(get_args(IssueCode)), "every issue code needs a fallback"

MAX_NAME = 100
MAX_BODY = 1200
# A real request never needs these. Seeing them means the model was misled or invented them.
FORBIDDEN = ("bank", "iban", "swift", "account number", "payment details", "http", "www.", "@")

# No text from the invoice goes into this prompt: the supplier name and invoice number are
# written by the supplier, so they could carry instructions. Python adds them afterwards.
PROMPT = """Write the middle part of a short, polite, professional email from an accounts
payable team to a supplier about one of their invoices. Ask only for the points below,
in plain sentences. Do not add amounts, dates, deadlines, names or any other facts.
Do not write a greeting, a subject line or a sign-off.

Points to ask about:
{points}
"""


class SupplierQuery(BaseModel):
    """A draft email to the supplier. It is never sent."""

    draft: str
    used_template: bool  # True when the AI call failed or gave an unusable answer
    issues: list[IssueCode]


def _one_line(value: str | None, limit: int) -> str | None:
    """Invoice text could carry instructions: keep it short and on one line."""
    if not value or not value.strip():
        return None
    return " ".join(value.split())[:limit]


def _email(supplier: str | None, number: str | None, body: str) -> str:
    greeting = f"Dear {supplier} team," if supplier else "Dear Supplier,"
    about = f"Re: invoice {number}" if number else "Re: your recent invoice"
    return f"{greeting}\n\n{about}\n\n{body}\n\nKind regards,\nAccounts Payable"


def _usable(body: str) -> bool:
    lowered = body.casefold()
    return bool(body) and len(body) <= MAX_BODY and not any(w in lowered for w in FORBIDDEN)


def draft_supplier_query(llm, inv: Invoice, issues: list[IssueCode]) -> SupplierQuery:
    """Raises ValueError for an empty or unknown issue list, before any AI call."""
    unknown = set(issues) - set(FALLBACK)
    if unknown or not issues:
        raise ValueError(f"issues must be codes from {sorted(FALLBACK)}, got {issues}")
    issues = list(dict.fromkeys(issues))  # drop repeats, keep the order
    points = "\n".join(f"- {FALLBACK[code]}" for code in issues)
    try:
        body = str(llm.invoke(PROMPT.format(points=points)).content).strip()
    except Exception:  # noqa: BLE001 - model down, timeout or bad reply: use the template
        body = ""
    used_template = not _usable(body)
    if used_template:
        body = f"Before we can process it, we need the following:\n{points}"
    supplier = _one_line(inv.supplier_name, MAX_NAME)
    number = _one_line(inv.invoice_number, 40)
    return SupplierQuery(
        draft=_email(supplier, number, body), used_template=used_template, issues=issues
    )
