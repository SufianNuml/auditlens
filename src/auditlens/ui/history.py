"""The History page: every run and every stored invoice (testable without Streamlit)."""

from auditlens.db.repo import connect, list_invoices, list_runs
from auditlens.ui.report import STATUS_TEXT, decision_text


def run_rows(db_path: str) -> list[dict]:
    """All runs, newest first, as table rows."""
    conn = connect(db_path, read_only=True)
    try:
        runs = list_runs(conn)  # oldest first
    finally:
        conn.close()
    return [
        {
            "Started": r["created_at"],
            "File": r["file_name"],
            "Status": STATUS_TEXT.get(r["status"], r["status"]),
            "Agent said": decision_text(r["raw_decision"]),
            "Final decision": decision_text(r["final_decision"]),
            "Run id": r["id"],
        }
        for r in reversed(runs)
    ]


def invoice_rows(db_path: str) -> list[dict]:
    """Stored invoices as table rows for the History page."""
    conn = connect(db_path, read_only=True)
    try:
        invoices = list_invoices(conn)
    finally:
        conn.close()
    return [
        {
            "Stored": i["created_at"],
            "Supplier": i["supplier"],
            "Number": i["invoice_number"] or "—",
            "Date": i["invoice_date"] or "—",
            "Total": f"{i['total']} {i['currency']}" if i["total"] else "—",
            "Status": i["status"],
            "Source": "AuditLens" if i["via_auditlens"] else "earlier records",
        }
        for i in invoices
    ]
