"""Investigate page: upload a PDF and watch the agent check it. Plan: docs/ui.md"""

import streamlit as st

from auditlens.audit import audit_record
from auditlens.db.repo import connect
from auditlens.ui.common import footer, page
from auditlens.ui.failures import OCR, Failure, from_error, model_down, refused
from auditlens.ui.investigate import investigate_saved, investigate_upload
from auditlens.ui.report import render_report
from auditlens.ui.services import get_services, init_session
from auditlens.ui.steps import DECISIONS, STAGES, step_text

page("Investigate", "Upload a PDF invoice and watch the agent check it.")
services = get_services()
init_session()


def run_live(start) -> None:
    """Run start(on_stage, on_entry) inside a live status box, then keep what to show in
    this tab's session (every later click is a rerun)."""
    lines: list[str] = []
    with st.status("Checking the file...", expanded=True) as status:

        def on_stage(stage: str) -> None:
            status.update(label=STAGES[stage])

        def on_entry(entry: dict) -> None:
            text = step_text(entry)
            if text:
                st.write(text)
                lines.append(text)

        outcome = start(on_stage, on_entry)
        failed = outcome.kind not in ("done", "duplicate") or outcome.result.status in (
            "error",
            "needs_ocr",
        )
        label = "Investigation stopped" if failed else "Investigation complete"
        if outcome.kind == "duplicate":
            label = "Already investigated: no model was called"
        status.update(label=label, state="error" if failed else "complete", expanded=not lines)
    result = outcome.result
    st.session_state.run_id = result.run_id if result else None
    st.session_state.investigation = {
        "kind": outcome.kind,
        "message": outcome.message,
        "lines": lines,
        "status": result.status if result else None,
        "final_decision": result.final_decision if result else None,
        "error": result.error if result else None,
        "earlier_id": outcome.earlier["id"] if outcome.earlier else None,
        "earlier_status": outcome.earlier["status"] if outcome.earlier else None,
        "path": outcome.path,
        "display_name": outcome.display_name,
        "dropped": outcome.dropped,
    }


def failure_of(shown: dict) -> Failure | None:
    """What went wrong, in words a reviewer can act on; None when nothing did."""
    if shown["kind"] == "rejected":
        return refused(shown["message"])
    if shown["kind"] == "model_down":
        return model_down(dropped=shown.get("dropped", False))
    if shown["status"] == "needs_ocr":
        return Failure(title=OCR)
    if shown["status"] == "error":
        return from_error(shown["error"] or "")
    return None


uploaded = st.file_uploader("Invoice PDF", type=["pdf"], key="upload")
just_ran = False  # the live status box is on screen in this rerun

# Only a button starts a run: the uploader keeps its file across reruns, and every click
# on the page is a rerun. Without the button, each click would investigate again.
if st.button("Investigate", type="primary", disabled=uploaded is None, key="investigate"):
    just_ran = True
    data, name = uploaded.getvalue(), uploaded.name
    run_live(
        lambda on_stage, on_entry: investigate_upload(services, data, name, on_stage, on_entry)
    )

shown = st.session_state.get("investigation")
failure = failure_of(shown) if shown else None

# Try again: the same saved file, as a new run. The failed run stays in the History.
retry_slot = st.empty()  # cleared once the retry has run, so no stale button is left
if failure and failure.retry and shown["path"] and retry_slot.button("Try again", key="retry"):
    just_ran = True
    path, name = shown["path"], shown["display_name"]
    run_live(lambda on_stage, on_entry: investigate_saved(services, path, name, on_stage, on_entry))
    retry_slot.empty()
    shown = st.session_state.investigation
    failure = failure_of(shown)

if shown:
    if failure:
        st.error(f"**{failure.title}**" + (f"\n\n{failure.detail}" if failure.detail else ""))
        if failure.fix:
            st.caption("To fix it, run this in a terminal, then try again:")
            st.code(failure.fix, language="bash")
        if shown["status"] == "error":
            st.caption("The failed run is kept in the History with its trace.")
    elif shown["kind"] == "duplicate":
        st.warning(
            f"{shown['message']} It was not investigated again and no model was called. "
            f"This upload is recorded as run `{st.session_state.run_id}`, flagged, pointing "
            f"to the original run `{shown['earlier_id']}` ({shown['earlier_status']})."
        )
        st.page_link(
            "pages/3_History.py",
            label="Open the earlier run",
            query_params={"run": shown["earlier_id"]},
        )
    else:
        final = DECISIONS[shown["final_decision"]]
        if shown["status"] == "awaiting_review":
            st.warning(f"Recommendation: **{final}**. A person must review it.")
            st.page_link("pages/2_Review_Queue.py", label="Go to the Review Queue")
        else:
            st.success(f"Final decision: **{final}**. Stored, no review needed.")

    if shown["lines"] and not just_ran:  # after a later click the status box is gone
        with st.expander("What the agent did", expanded=False):
            for line in shown["lines"]:
                st.write(line)
    if not failure and shown["kind"] == "done":
        conn = connect(services.db_path, read_only=True)
        try:
            record = audit_record(conn, st.session_state.run_id)
        finally:
            conn.close()
        render_report(record, key=f"investigate-{record['run_id']}")

footer()
