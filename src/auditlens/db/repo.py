"""Database access. All SQL lives in this package, nowhere else."""

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from auditlens.schemas import Invoice

SCHEMA = Path(__file__).parent / "schema.sql"
JSON_COLUMNS = {"extracted_json", "overrides_json", "trace_json"}
RUN_COLUMNS = JSON_COLUMNS | {
    "status",
    "error",
    "raw_decision",
    "final_decision",
    "confidence",
    "reasoning",
    "draft_email",
    "steps",
    "model",
    "duplicate_of",
}
FINISHED = {"completed", "error", "needs_ocr"}


def connect(db_path: str, read_only: bool = False) -> sqlite3.Connection:
    """Open the database. The agent's tools must only ever get a read-only connection."""
    if read_only:
        # as_uri() escapes spaces and characters such as # that would break the URI
        uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
        # isolation_level=None: otherwise a blocked write leaves a transaction open, and
        # the connection keeps showing old data
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False, isolation_level=None)
    else:
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")  # readers keep working during a write
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str) -> None:
    """Create the tables. Safe to run on an existing database."""
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    finally:
        conn.close()


def normalize_invoice_number(value: str) -> str:
    """INV-1025, inv 1025 and INV_1025 all become INV1025."""
    return "".join(ch for ch in value.upper() if ch.isalnum())


def normalize_supplier_name(value: str) -> str:
    """Ignore case, extra spaces, dots and commas: "ABC Trading, L.L.C." = "abc trading llc"."""
    return " ".join(value.casefold().replace(".", "").replace(",", " ").split())


def money_text(value: Decimal | None) -> str | None:
    """The one format used for money in the database: 5145 -> "5145.00"."""
    return None if value is None else str(value.quantize(Decimal("0.01"), ROUND_HALF_UP))


def now() -> str:
    """The current UTC time as an ISO string, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """Save everything inside the block, or nothing.

    Blocks can be nested. Plain `with conn:` cannot: the inner block would commit the
    outer one halfway. If an inner block fails, only its own changes are undone.
    """
    nested = conn.in_transaction
    conn.execute("SAVEPOINT nested" if nested else "BEGIN IMMEDIATE")
    try:
        yield
        conn.execute("RELEASE nested" if nested else "COMMIT")
    except BaseException:
        if nested:
            conn.execute("ROLLBACK TO nested")
            conn.execute("RELEASE nested")
        elif conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


# ------------------------------------------------------------------ runs
def create_run(conn: sqlite3.Connection, file_name: str, file_hash: str) -> str:
    """Add a run row with status 'extracting' and return its new id."""
    run_id = str(uuid.uuid4())
    with transaction(conn):
        conn.execute(
            "INSERT INTO agent_runs (id, file_name, file_hash, status, created_at)"
            " VALUES (?, ?, ?, 'extracting', ?)",
            (run_id, file_name, file_hash, now()),
        )
    return run_id


def update_run(conn: sqlite3.Connection, run_id: str, **changes) -> None:
    """Change columns of one run. Pass *_json columns as Python data, not as JSON text."""
    unknown = set(changes) - RUN_COLUMNS
    if unknown or not changes:
        raise ValueError(f"cannot update these run columns: {sorted(unknown)}")
    values = {
        k: json.dumps(v, default=str) if k in JSON_COLUMNS and v is not None else v
        for k, v in changes.items()
    }
    if changes.get("status") in FINISHED:
        values["finished_at"] = now()
    # column names come from RUN_COLUMNS, never from outside
    assignments = ", ".join(f"{column} = ?" for column in values)
    with transaction(conn):
        cur = conn.execute(
            f"UPDATE agent_runs SET {assignments} WHERE id = ?", (*values.values(), run_id)
        )
        if cur.rowcount == 0:
            raise LookupError(f"no run with id {run_id}")


def _run_dict(row: sqlite3.Row) -> dict:
    run = dict(row)
    for column in JSON_COLUMNS:
        if run[column] is not None:
            run[column] = json.loads(run[column])
    return run


def load_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
    """One run as a dict, or None if there is no such run."""
    row = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
    return _run_dict(row) if row else None


def list_runs(conn: sqlite3.Connection, status: str | None = None) -> list[dict]:
    """Oldest first, so a review queue is handled in order."""
    rows = conn.execute(
        "SELECT * FROM agent_runs WHERE ? IS NULL OR status = ? ORDER BY created_at, rowid",
        (status, status),
    )
    return [_run_dict(row) for row in rows]


SAME_FILE = "same_file"  # the trace event of a run that only records a resubmission
HANDLED = ("completed", "awaiting_review")  # a run that settled, or will, its file


def original_run(conn: sqlite3.Connection, file_hash: str) -> dict | None:
    """The first run that investigated this exact file and settled it (or waits for a
    person to). Runs that only recorded a resubmission do not count, so every later
    upload points to the same original."""
    for run in reversed(runs_for_file(conn, file_hash)):  # oldest first
        trace = run["trace_json"] or []
        if run["status"] in HANDLED and not (trace and trace[0]["event"] == SAME_FILE):
            return run
    return None


def runs_for_file(conn: sqlite3.Connection, file_hash: str) -> list[dict]:
    """Every run of this exact file, newest first."""
    rows = conn.execute(
        "SELECT * FROM agent_runs WHERE file_hash = ? ORDER BY created_at DESC, rowid DESC",
        (file_hash,),
    )
    return [_run_dict(row) for row in rows]


# ------------------------------------------------------------------ suppliers and invoices
def get_or_create_supplier(
    conn: sqlite3.Connection, name: str, trn: str | None = None, first_seen: str | None = None
) -> int:
    """Find a supplier by normalized name, then by TRN, or add it. A known TRN is never
    overwritten.

    A UAE TRN belongs to one registered business. Without the TRN lookup, the same
    supplier written another way ("GULF TECH TRADING CO" for "Gulf Tech Trading LLC")
    became a second supplier with the same TRN (docs/failure_scenarios.md, scenario 7).
    """
    key = normalize_supplier_name(name)
    if not key:
        raise ValueError("supplier name is empty")
    with transaction(conn):
        row = conn.execute(
            "SELECT id, trn FROM suppliers WHERE name_normalized = ?", (key,)
        ).fetchone()
        if row is None and trn:
            same_trn = conn.execute("SELECT id, trn FROM suppliers WHERE trn = ?", (trn,))
            matches = same_trn.fetchall()
            row = matches[0] if len(matches) == 1 else None  # never guess between two
        if row is None:
            return conn.execute(
                "INSERT INTO suppliers (name, name_normalized, trn, first_seen)"
                " VALUES (?, ?, ?, ?)",
                (name.strip(), key, trn or None, first_seen or now()[:10]),
            ).lastrowid
        if trn and not row["trn"]:
            conn.execute("UPDATE suppliers SET trn = ? WHERE id = ?", (trn, row["id"]))
        return row["id"]


def insert_invoice(
    conn: sqlite3.Connection,
    inv: Invoice,
    status: str,
    file_hash: str | None = None,
    created_at: str | None = None,
) -> int:
    """Store an invoice and update its supplier's counts, all or nothing.

    Raises sqlite3.IntegrityError when the invoice number or the file is already stored.
    """
    created_at = created_at or now()
    number = inv.invoice_number
    normalized = normalize_invoice_number(number) if number else None
    if not normalized:  # blank, or only symbols such as "---": the same as no number
        number = normalized = None
    with transaction(conn):
        supplier_id = get_or_create_supplier(
            conn, inv.supplier_name or "", inv.supplier_trn, first_seen=created_at[:10]
        )
        invoice_id = conn.execute(
            "INSERT INTO invoices (supplier_id, invoice_number, invoice_number_normalized,"
            " invoice_date, subtotal, vat_amount, total, currency, status, file_hash, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                supplier_id,
                number,
                normalized,
                inv.invoice_date.isoformat() if inv.invoice_date else None,
                money_text(inv.subtotal),
                money_text(inv.vat_amount),
                money_text(inv.total),
                inv.currency or "AED",
                status,
                file_hash,
                created_at,
            ),
        ).lastrowid
        conn.execute(
            "UPDATE suppliers SET invoice_count = invoice_count + 1,"
            " times_flagged = times_flagged + ? WHERE id = ?",
            (int(status == "flagged"), supplier_id),
        )
    return invoice_id


def find_stored_invoice(conn: sqlite3.Connection, inv: Invoice, file_hash: str) -> int | None:
    """The id of an invoice already stored with the same file, or with the same supplier
    (by name or by TRN, as the duplicate search matches it) and invoice number."""
    row = conn.execute("SELECT id FROM invoices WHERE file_hash = ?", (file_hash,)).fetchone()
    number = normalize_invoice_number(inv.invoice_number or "")
    trn = (inv.supplier_trn or "").strip() or None
    if row is None and number and (inv.supplier_name or trn):
        row = conn.execute(
            "SELECT i.id FROM invoices i JOIN suppliers s ON s.id = i.supplier_id"
            " WHERE (s.name_normalized = ? OR s.trn = ?) AND i.invoice_number_normalized = ?"
            " ORDER BY i.id",
            (normalize_supplier_name(inv.supplier_name or ""), trn, number),
        ).fetchone()
    return row["id"] if row else None


def list_invoices(conn: sqlite3.Connection, limit: int = 500) -> list[dict]:
    """Stored invoices with their supplier's name, newest first."""
    rows = conn.execute(
        "SELECT i.id, s.name AS supplier, i.invoice_number, i.invoice_date, i.total,"
        " i.currency, i.status, i.created_at,"
        # stored by an AuditLens run (not loaded from earlier records, some of which
        # have a file hash too)
        " EXISTS (SELECT 1 FROM agent_runs r WHERE r.file_hash = i.file_hash"
        "  AND r.status = 'completed' AND r.duplicate_of IS NULL) AS via_auditlens"
        " FROM invoices i JOIN suppliers s ON s.id = i.supplier_id"
        " ORDER BY i.created_at DESC, i.id DESC LIMIT ?",
        (limit,),
    )
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ reviews
def has_review(conn: sqlite3.Connection, run_id: str) -> bool:
    """A run is decided once: a decision for it is already in review_log."""
    found = conn.execute("SELECT 1 FROM review_log WHERE run_id = ? LIMIT 1", (run_id,))
    return found.fetchone() is not None


def append_review(
    conn: sqlite3.Connection, run_id: str, reviewer: str, decision: str, reason: str | None = None
) -> int:
    """Add one human decision. There is no update or delete, on purpose."""
    with transaction(conn):
        return conn.execute(
            "INSERT INTO review_log (run_id, reviewer, decision, reason, decided_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (run_id, reviewer, decision, reason, now()),
        ).lastrowid
