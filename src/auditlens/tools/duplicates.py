"""Tool 2: look for earlier copies of an invoice. Plain SQL, no AI."""

import sqlite3
from typing import Literal

from pydantic import BaseModel

from auditlens.db.repo import money_text, normalize_invoice_number, normalize_supplier_name
from auditlens.schemas import Invoice

Reason = Literal["same_file", "same_supplier_and_number", "same_supplier_total_date"]

SELECT = """
    SELECT i.id AS invoice_id, i.invoice_number, i.invoice_date, i.total, s.name AS supplier
    FROM invoices i JOIN suppliers s ON s.id = i.supplier_id
"""
# The TRN also identifies the supplier, so a differently written name is still found.
SAME_SUPPLIER = "(s.name_normalized = :name OR s.trn = :trn)"


class DuplicateMatch(BaseModel):
    """An earlier stored invoice that may be the same one, and the reason."""

    invoice_id: int
    invoice_number: str | None
    invoice_date: str | None
    total: str | None
    supplier: str
    reason: Reason


class DuplicateReport(BaseModel):
    """All possible duplicates, and the rules that could not run because a value was missing."""

    matches: list[DuplicateMatch]  # strongest reason first, each invoice only once
    not_checked: list[Reason]


def find_duplicates(conn: sqlite3.Connection, inv: Invoice, file_hash: str) -> DuplicateReport:
    """Earlier stored invoices with the same file, supplier and number, or supplier, total and date."""
    values = {
        "hash": file_hash,
        "name": normalize_supplier_name(inv.supplier_name or "") or None,
        "trn": (inv.supplier_trn or "").strip() or None,
        "number": normalize_invoice_number(inv.invoice_number or "") or None,
        "total": money_text(inv.total),
        "date": inv.invoice_date.isoformat() if inv.invoice_date else None,
    }
    has_supplier = bool(values["name"] or values["trn"])
    levels: list[tuple[Reason, bool, str]] = [
        ("same_file", True, "i.file_hash = :hash"),
        (
            "same_supplier_and_number",
            has_supplier and values["number"] is not None,
            f"{SAME_SUPPLIER} AND i.invoice_number_normalized = :number",
        ),
        (
            "same_supplier_total_date",
            has_supplier and None not in (values["total"], values["date"]),
            f"{SAME_SUPPLIER} AND i.total = :total AND i.invoice_date = :date",
        ),
    ]
    found: dict[int, DuplicateMatch] = {}
    not_checked: list[Reason] = []
    for reason, can_check, where in levels:
        if not can_check:
            not_checked.append(reason)
            continue
        for row in conn.execute(f"{SELECT} WHERE {where} ORDER BY i.id", values):
            found.setdefault(row["invoice_id"], DuplicateMatch(**dict(row), reason=reason))
    return DuplicateReport(matches=list(found.values()), not_checked=not_checked)
