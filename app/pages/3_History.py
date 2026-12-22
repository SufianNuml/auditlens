"""History page: every run and stored invoice, with the full audit trail. Plan: docs/ui.md"""

import streamlit as st

from auditlens.agent.trace import describe
from auditlens.audit import audit_record
from auditlens.db.repo import connect
from auditlens.ui.common import footer, page
from auditlens.ui.history import invoice_rows, run_rows
from auditlens.ui.report import render_report
from auditlens.ui.services import get_services, init_session

page("History", "Every run and stored invoice, with its full audit trail.")
services = get_services()
init_session()

runs = run_rows(services.db_path)
runs_tab, invoices_tab = st.tabs([f"Runs ({len(runs)})", "Stored invoices"])

with runs_tab:
    if not runs:
        st.info("No investigations yet.")
    else:
        st.dataframe(runs, hide_index=True)
        ids = [r["Run id"] for r in runs]
        labels = {
            r["Run id"]: f"{r['Started']} · {r['File']} · {r['Final decision']}" for r in runs
        }
        wanted = st.query_params.get("run")  # from a link, e.g. "Open the earlier run"
        chosen = st.selectbox(
            "Open a run",
            ids,
            index=ids.index(wanted) if wanted in ids else 0,
            format_func=labels.get,
            key="history_run",
        )
        conn = connect(services.db_path, read_only=True)
        try:
            record = audit_record(conn, chosen)
        finally:
            conn.close()
        st.caption(f"Run id `{record['run_id']}` · model {record['model'] or '—'}")
        if record["error"]:
            st.error(f"This run stopped with an error: {record['error']}")
        render_report(record, key=f"history-{chosen}")
        with st.expander("Full audit trace (every event, in order)"):
            if record["trace"]:
                st.code("\n".join(describe(e) for e in record["trace"]), language=None)
            else:
                st.caption("No trace for this run.")

with invoices_tab:
    invoices = invoice_rows(services.db_path)
    if invoices:
        st.dataframe(invoices, hide_index=True)
        st.caption(
            "This is the agent's memory: the supplier history every new investigation "
            "reads. 'Earlier records' were loaded before AuditLens."
        )
    else:
        st.info("No invoices stored yet.")

footer()
