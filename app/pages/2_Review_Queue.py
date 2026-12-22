"""Review Queue page: decide runs that wait for a person. Plan: docs/ui.md"""

import streamlit as st

from auditlens.audit import audit_record
from auditlens.db.repo import connect
from auditlens.ui.common import footer, page
from auditlens.ui.report import decision_text, render_report
from auditlens.ui.review_queue import CHOICES, NEEDS_REASON, can_submit, pending_runs, submit
from auditlens.ui.services import get_services, init_session, widget_key

page("Review Queue", "Runs waiting for a person: flagged first, oldest first.")
services = get_services()
init_session()


def keep_reviewer() -> None:
    """Copy the typed reviewer name into session state, so it survives a page change."""
    # widget values are dropped when the user visits another page; session_state is not
    st.session_state.reviewer = st.session_state.reviewer_input


st.text_input(
    "Your name (recorded with every decision)",
    value=st.session_state.reviewer,
    key="reviewer_input",
    on_change=keep_reviewer,
)
st.caption("v1 limit: a typed name, not a login. See the README.")
reviewer = st.session_state.reviewer

if message := st.session_state.pop("queue_message", None):
    ok, text = message
    (st.success if ok else st.error)(text)

runs = pending_runs(services.db_path)
st.subheader(f"{len(runs)} waiting")
if not runs:
    st.info("Nothing waits for review.")

for run in runs:
    run_id = run["id"]
    with st.container(border=True):
        st.markdown(
            f"**{run['file_name']}** · recommendation **{decision_text(run['final_decision'])}**"
            f" · {run['created_at']}"
        )
        with st.expander("Full report"):
            conn = connect(services.db_path, read_only=True)
            try:
                record = audit_record(conn, run_id)
            finally:
                conn.close()
            render_report(record, key=widget_key("queue", run_id))

        reason = st.text_input("Reason (required to override)", key=widget_key("reason", run_id))
        columns = st.columns(len(CHOICES))
        for column, (decision, label) in zip(columns, CHOICES.items(), strict=True):
            needs = " (type a reason first)" if decision in NEEDS_REASON else ""
            if column.button(
                label,
                key=widget_key(decision, run_id),
                disabled=not can_submit(decision, reviewer, reason),
                help=f"{label}{needs}",
                type="primary" if decision == "approve_recommendation" else "secondary",
            ):
                st.session_state.queue_message = submit(
                    services, run_id, reviewer, decision, reason
                )
                st.rerun()  # the decided run leaves the queue

if runs and not reviewer.strip():
    st.warning("Type your name above to enable the decision buttons.")

footer()
