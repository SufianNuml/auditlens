"""The report panel: one run, shown the same way on every page.

Input is audit.audit_record(conn, run_id). The pure functions build what is shown (and
are tested without Streamlit); render_report puts it on the page, in this order:

  decision badge and confidence -> policy gate notice -> why a person must look
  -> checks (green/red rows) -> extracted fields and pre-flight warnings
  -> the agent's reasons and evidence -> tool trace -> draft email (copy, never send)

The gate notice is shown in a warning box on purpose: the gate changing the agent's
decision is the safety design working, not a flaw to hide.
"""

import json

import streamlit as st

from auditlens.ui.steps import DECISIONS, tool_label

BADGE_COLOR = {"clear": "green", "flag": "red", "request_info": "orange"}
CHECK_MARK = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
CHECK_NAMES = {
    "calculations": "Calculations",
    "duplicates": "Duplicates",
    "required_fields": "Required fields",
    "supplier": "Supplier history",
    "injection": "Instructions hidden in the document",
}
FIELD_NAMES = {
    "supplier_name": "Supplier",
    "supplier_trn": "TRN",
    "invoice_number": "Invoice number",
    "invoice_date": "Invoice date",
    "currency": "Currency",
    "subtotal": "Subtotal",
    "vat_rate": "VAT rate (%)",
    "vat_amount": "VAT amount",
    "total": "Total",
}
STATUS_TEXT = {
    "awaiting_review": "waiting for a person in the Review Queue",
    "completed": "completed",
    "investigating": "investigated (not stored)",
    "error": "stopped by an error",
    "needs_ocr": "not readable (scanned)",
    "extracting": "being read",
}


def decision_text(decision: str | None) -> str:
    """A decision in words, or 'none'."""
    return DECISIONS.get(decision, "none") if decision else "none"


def same_file_notice(record: dict) -> str | None:
    """For a run that only recorded a resubmission of the same file (Phase 11)."""
    first = record["trace"][0] if record["trace"] else None
    if not first or first["event"] != "same_file":
        return None
    stored = record["stored_invoice"]
    where = f" Its invoice is stored as #{stored['id']} ({stored['status']})." if stored else ""
    return (
        f"The same file was uploaded again. Not investigated again, no model was called: "
        f"see the original run `{first['original_run']}` ({first['original_status']}).{where}"
    )


def gate_notice(record: dict) -> str | None:
    """'Agent said clear; the policy gate changed it to flag: <reasons>', or None."""
    overrides = record["overrides"]
    if not overrides:
        return None
    reasons = "; ".join(o["reason"] for o in overrides)
    final = decision_text(record["final_decision"])
    if record["raw_decision"] is None:
        return f"The agent gave no valid recommendation; the policy gate set **{final}**: {reasons}"
    raw = decision_text(record["raw_decision"])
    return f"Agent said **{raw}**; the policy gate changed it to **{final}**: {reasons}"


def check_lines(record: dict) -> list[str]:
    """One markdown line per check, with its mark."""
    return [
        f"{CHECK_MARK[c['status']]} **{CHECK_NAMES.get(c['name'], c['name'])}**: {c['detail']}"
        for c in record["checks"]
    ]


def field_rows(extracted: dict | None) -> list[dict]:
    """Extracted fields as table rows, with a dash for an empty one."""
    if not extracted:
        return []
    return [
        {"Field": label, "Value": "—" if extracted.get(key) in (None, "") else extracted[key]}
        for key, label in FIELD_NAMES.items()
    ]


def preflight_warnings(preflight: dict | None) -> list[str]:
    """The pre-flight facts worth a warning, as sentences."""
    if not preflight:
        return []
    found = []
    if preflight.get("missing_fields"):
        found.append(f"Missing or invalid fields: {', '.join(preflight['missing_fields'])}")
    if preflight.get("ungrounded_amounts"):
        amounts = ", ".join(preflight["ungrounded_amounts"])
        found.append(f"Amounts not printed in the PDF text (check them by eye): {amounts}")
    if preflight.get("injection_hits"):
        found.append(
            "Text that tries to instruct the reviewer: " + ", ".join(preflight["injection_hits"])
        )
    return found


def recommendation_entry(trace: list[dict]) -> dict | None:
    """The last recommendation in a trace, or None."""
    return next((e for e in reversed(trace) if e["event"] == "recommendation"), None)


STOP_TEXT = {
    "repeated_call": "loop protection: the agent asked for a call it had already made",
    "step_limit": "the step budget ran out before the agent finished",
}


def trace_rows(trace: list[dict]) -> list[dict]:
    """The tool calls and results, one row each, and where the loop was stopped."""
    rows = []
    for e in trace:
        if e["event"] == "tool_call":
            args = "" if e["args"] in ({}, "") else json.dumps(e["args"], default=str)
            step = f"call {e['tool']}" + (" (repeat, not run)" if e.get("not_run") else "")
            rows.append({"#": e["seq"], "Step": step, "Detail": args or "(no arguments)"})
        elif e["event"] == "stop" and e["reason"] != "no_more_tools":
            rows.append({"#": e["seq"], "Step": "stopped", "Detail": STOP_TEXT[e["reason"]]})
        elif e["event"] == "step_limit":
            rows.append({"#": e["seq"], "Step": "stopped", "Detail": STOP_TEXT["step_limit"]})
        elif e["event"] == "tool_result":
            detail = e["summary"] if e["ok"] else f"FAILED: {e['error']}"
            rows.append({"#": e["seq"], "Step": f"{e['tool']} answered", "Detail": detail})
    return rows


def render_report(record: dict, key: str) -> None:
    """key: unique per place the report is shown (widget keys, e.g. the email box)."""
    final = record["final_decision"]
    with st.container(border=True):
        left, right = st.columns([3, 2])
        with left:
            st.badge(decision_text(final).upper(), color=BADGE_COLOR.get(final, "gray"), icon=None)
            if record["confidence"] is not None:
                st.caption(f"Agent confidence {record['confidence']:.0%}")
        with right:
            st.caption(f"Status: {STATUS_TEXT.get(record['status'], record['status'])}")
            if record["review"]:
                review = record["review"]
                st.caption(
                    f"Reviewed by {review['reviewer']}: {review['decision']}"
                    + (f" ({review['reason']})" if review["reason"] else "")
                )
            if record["outcome"]:
                st.caption(f"Acted on: {decision_text(record['outcome'])}")

        if same := same_file_notice(record):
            st.warning(same, icon="📄")
        if notice := gate_notice(record):
            st.warning(notice, icon="🛡️")
        if record["human_reasons"]:
            st.info(
                "A person must review this because:\n"
                + "\n".join(f"- {r}" for r in record["human_reasons"])
            )

        st.subheader("Checks", divider=False)
        lines = check_lines(record)
        if lines:
            for line in lines:
                st.markdown(line)
        else:
            st.caption("No checks recorded for this run.")

        st.subheader("Invoice fields", divider=False)
        for warning in preflight_warnings(record["preflight"]):
            st.warning(warning)
        rows = field_rows(record["extracted"])
        if rows:
            st.dataframe(rows, hide_index=True)
            items = (record["extracted"] or {}).get("line_items") or []
            if items:
                st.caption("Line items")
                st.dataframe(items, hide_index=True)

        rec = recommendation_entry(record["trace"])
        if rec:
            st.subheader("The agent's reasons", divider=False)
            for reason in rec["reasons"]:
                st.markdown(f"- {reason}")
            evidence = ", ".join(tool_label(e) for e in rec["evidence"]) or "none"
            st.caption(f"Evidence cited: {evidence}")

        with st.expander("Tool trace: every call and answer"):
            steps = trace_rows(record["trace"])
            if steps:
                st.dataframe(steps, hide_index=True)
            else:
                st.caption("No tools were called.")

        if record["draft_email"]:
            st.subheader("Draft email to the supplier", divider=False)
            st.caption(
                "AuditLens never sends anything. Edit the text, then copy it into your own "
                "email (copy icon on the box below the editor)."
            )
            edited = st.text_area(
                "Draft", value=record["draft_email"], height=200, key=f"{key}-email"
            )
            st.code(edited, language=None, wrap_lines=True)
