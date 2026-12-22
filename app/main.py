"""AuditLens app, start page. Run: streamlit run app/main.py"""

import streamlit as st

from auditlens.db.repo import connect, list_runs
from auditlens.ui.common import footer, page
from auditlens.ui.services import get_services, init_session, model_status

page(
    "AuditLens",
    "A local AI agent that investigates UAE supplier invoices. A person makes the final call.",
)

st.markdown("""
**How it works**

1. **Investigate**: upload a PDF invoice. The agent reads it and decides which checks to
   run (arithmetic, duplicates, supplier history). You watch each step.
2. A **policy gate** in plain code re-checks the facts. It can only make the decision
   stricter, never looser.
3. Anything uncertain waits in the **Review Queue** for a person. Overrides need a reason.
4. **History** keeps every run with its full audit trail.
""")

services = get_services()
init_session()

ok, message = model_status()
(st.success if ok else st.error)(message)

conn = connect(services.db_path, read_only=True)
try:
    waiting = len(list_runs(conn, "awaiting_review"))
finally:
    conn.close()
st.metric("Runs waiting for review", waiting)

st.page_link("pages/1_Investigate.py", label="Investigate an invoice", icon="🔎")
st.page_link("pages/2_Review_Queue.py", label="Review Queue", icon="📝")
st.page_link("pages/3_History.py", label="History", icon="📚")
st.page_link("pages/4_Evaluation.py", label="Evaluation results", icon="📊")

footer()
