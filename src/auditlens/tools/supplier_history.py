"""Tool 3: what we know about the invoice's supplier. Plain SQL, no AI."""

import sqlite3
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from auditlens.db.repo import money_text, normalize_supplier_name
from auditlens.schemas import Invoice


class SupplierHistory(BaseModel):
    """What the database knows about the invoice's supplier."""

    is_new_supplier: bool
    matched_by: Literal["name", "trn"] | None  # how the supplier was recognised
    name_on_record: str | None
    trn_matches: bool | None  # None when either TRN is missing
    invoice_count: int
    times_flagged: int
    first_seen: str | None
    last_invoice_date: str | None
    average_total: str | None  # two decimals, like all money in the database


def _find_supplier(conn: sqlite3.Connection, inv: Invoice) -> tuple[sqlite3.Row | None, str]:
    name = normalize_supplier_name(inv.supplier_name or "")
    trn = (inv.supplier_trn or "").strip()
    if name:
        row = conn.execute("SELECT * FROM suppliers WHERE name_normalized = ?", (name,)).fetchone()
        if row:
            return row, "name"
    if trn:  # the name may be misread or changed; the TRN still identifies the supplier
        row = conn.execute(
            "SELECT * FROM suppliers WHERE trn = ? ORDER BY id LIMIT 1", (trn,)
        ).fetchone()
        if row:
            return row, "trn"
    return None, ""


def supplier_history(conn: sqlite3.Connection, inv: Invoice) -> SupplierHistory:
    """Find the supplier by name, else by TRN, and summarise its past invoices."""
    supplier, matched_by = _find_supplier(conn, inv)
    if supplier is None:
        return SupplierHistory(
            is_new_supplier=True,
            matched_by=None,
            name_on_record=None,
            trn_matches=None,
            invoice_count=0,
            times_flagged=0,
            first_seen=None,
            last_invoice_date=None,
            average_total=None,
        )
    rows = conn.execute(
        "SELECT total, invoice_date FROM invoices WHERE supplier_id = ?", (supplier["id"],)
    ).fetchall()
    totals = [Decimal(r["total"]) for r in rows if r["total"] is not None]
    dates = [r["invoice_date"] for r in rows if r["invoice_date"]]
    trn = (inv.supplier_trn or "").strip()
    return SupplierHistory(
        is_new_supplier=False,
        matched_by=matched_by,
        name_on_record=supplier["name"],
        trn_matches=trn == supplier["trn"] if trn and supplier["trn"] else None,
        invoice_count=supplier["invoice_count"],
        times_flagged=supplier["times_flagged"],
        first_seen=supplier["first_seen"],
        last_invoice_date=max(dates, default=None),
        average_total=money_text(sum(totals) / len(totals)) if totals else None,
    )
