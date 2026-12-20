"""Create the database and load the known suppliers and their past invoices.

Run from the project folder:
    python scripts/seed_db.py            create it; refuses if it already has data
    python scripts/seed_db.py --reset    delete everything in it and start again

Reads data/seed_history.json (made by generate_seed_history.py). The result is the
same every time. Uses the same repo functions as the app, so the same normalization.
"""

import json
import sys
from pathlib import Path

from auditlens.config import settings
from auditlens.db.repo import (
    connect,
    get_or_create_supplier,
    init_db,
    insert_invoice,
    transaction,
)
from auditlens.schemas import Invoice

SEED_FILE = Path(__file__).resolve().parents[1] / "data" / "seed_history.json"
TABLES = ("suppliers", "invoices", "agent_runs", "review_log")


def count_rows(conn) -> dict[str, int]:
    return {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}


def delete_db(db_path: str) -> None:
    for suffix in ("", "-wal", "-shm"):
        Path(db_path + suffix).unlink(missing_ok=True)


def seed(db_path: str, seed_file: Path = SEED_FILE) -> dict[str, int]:
    """Fill an empty or new database. Returns the number of rows per table."""
    data = json.loads(seed_file.read_text(encoding="utf-8"))
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    init_db(db_path)
    conn = connect(db_path)
    try:
        existing = count_rows(conn)
        if any(existing.values()):
            raise ValueError(f"the database already has data: {existing}")
        with transaction(conn):
            names = {}
            for s in data["suppliers"]:
                names[s["trn"]] = s["name"]
                get_or_create_supplier(conn, s["name"], s["trn"], first_seen=s["first_seen"])
            for row in data["invoices"]:
                fields = {k: v for k, v in row.items() if k in Invoice.model_fields}
                inv = Invoice(supplier_name=names[row["supplier_trn"]], **fields)
                insert_invoice(
                    conn, inv, row["status"], row["file_sha256"], created_at=row["invoice_date"]
                )
            for s in data["suppliers"]:
                flagged = conn.execute(
                    "SELECT times_flagged FROM suppliers WHERE trn = ?", (s["trn"],)
                ).fetchone()[0]
                assert flagged == s["times_flagged"], f"{s['name']}: flagged count differs"
        return count_rows(conn)
    finally:
        conn.close()


def main(args: list[str]) -> None:
    if set(args) - {"--reset"}:
        sys.exit(__doc__)
    path = Path(settings.db_path).resolve()
    if "--reset" in args:
        try:
            delete_db(str(path))
        except PermissionError:
            sys.exit(f"{path} is in use. Close the app or the SQLite viewer and try again.")
    try:
        rows = seed(str(path))
    except ValueError as exc:
        sys.exit(f"{exc}\nNothing was changed. To delete it all and start again, add --reset")
    print(f"Done: {rows['suppliers']} suppliers, {rows['invoices']} past invoices -> {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
