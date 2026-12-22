"""The four agent tools, built for one run.

The model sees only each tool's name, description and (for draft_supplier_query) the
issue codes. The invoice, file hash and database connection stay inside the closures,
so the model cannot change or invent them.
"""

import sqlite3
from collections.abc import Callable

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, ValidationError

from auditlens.schemas import Invoice
from auditlens.tools.calculations import check_calculations
from auditlens.tools.duplicates import find_duplicates
from auditlens.tools.result import ToolResult
from auditlens.tools.supplier_history import supplier_history
from auditlens.tools.supplier_query import IssueCode
from auditlens.tools.supplier_query import draft_supplier_query as draft_supplier_query_fn

TOOL_NAMES = (
    "verify_calculations",
    "search_duplicates",
    "get_supplier_history",
    "draft_supplier_query",
)


class RunContext(BaseModel):
    """What the tools know about the run. Built by the pipeline, never by the model."""

    model_config = ConfigDict(frozen=True)

    invoice: Invoice
    file_hash: str
    ungrounded_amounts: list[str]  # from validators.ungrounded_amounts


def _safely(work: Callable[[], ToolResult]) -> str:
    """Tools never raise to the model: any failure becomes ok=false."""
    try:
        result = work()
    except Exception as exc:  # noqa: BLE001 - reported to the agent and the policy gate
        result = ToolResult(
            ok=False, summary="The tool failed.", error=f"{type(exc).__name__}: {exc}"[:300]
        )
    return result.model_dump_json()


def _bad_arguments(error: ValidationError) -> str:
    allowed = ", ".join(IssueCode.__args__)
    return ToolResult(
        ok=False,
        summary="The tool was called with invalid issue codes.",
        error=f"use only these codes: {allowed}",
    ).model_dump_json()


def build_tools(ctx: RunContext, conn_ro: sqlite3.Connection, llm) -> list[BaseTool]:
    """The agent's four tools for one invoice. The database tools read only through conn_ro."""
    inv = ctx.invoice

    def calculations() -> ToolResult:
        report = check_calculations(inv)
        parts = [
            (
                f"{len(report.issues)} calculation issue(s) found."
                if report.issues
                else "No calculation issues found."
            )
        ]
        if report.not_checked:
            parts.append(f"Not checked, values missing: {', '.join(report.not_checked)}.")
        if ctx.ungrounded_amounts:
            parts.append(
                f"Not found in the PDF text: {', '.join(ctx.ungrounded_amounts)}. "
                "These may be extraction errors."
            )
        data = {**report.model_dump(), "ungrounded_amounts": ctx.ungrounded_amounts}
        return ToolResult(ok=True, summary=" ".join(parts), data=data)

    def duplicates() -> ToolResult:
        report = find_duplicates(conn_ro, inv, ctx.file_hash)
        if report.matches:
            first = report.matches[0]
            summary = (
                f"{len(report.matches)} possible duplicate(s). Strongest: invoice "
                f"{first.invoice_number} from {first.invoice_date}, reason {first.reason}."
            )
        else:
            summary = "No earlier copy of this invoice found."
        if report.not_checked:
            summary += f" Not checked, values missing: {', '.join(report.not_checked)}."
        return ToolResult(ok=True, summary=summary, data=report.model_dump())

    def history() -> ToolResult:
        h = supplier_history(conn_ro, inv)
        if h.is_new_supplier:
            summary = "New supplier: no earlier invoices on record."
        else:
            summary = (
                f"Known supplier ({h.name_on_record}): {h.invoice_count} earlier invoice(s), "
                f"flagged {h.times_flagged} time(s)."
            )
            if h.matched_by == "trn":
                summary += " Recognised by TRN only: the name on the invoice is different."
            if h.trn_matches is False:
                summary += " WARNING: the TRN differs from the one on record."
        return ToolResult(ok=True, summary=summary, data=h.model_dump())

    @tool
    def verify_calculations() -> str:
        """Check the arithmetic of this invoice: each line total, the subtotal, the VAT rate
        (standard 5%), the VAT amount and the grand total.
        Use it on every invoice that has amounts. Returns passed true/false, each issue with
        the expected and printed amount, checks that could not run, and amounts that were
        not found in the PDF text (possible extraction errors)."""
        return _safely(calculations)

    @tool
    def search_duplicates() -> str:
        """Look for earlier copies of this invoice in the database: the same file, the same
        supplier and invoice number written differently, or the same supplier, total and
        date. Use it on every invoice before recommending clear. Returns the matches with
        the reason for each."""
        return _safely(duplicates)

    @tool
    def get_supplier_history() -> str:
        """Look up this invoice's supplier: whether they are new, how many invoices they
        sent, how often they were flagged, and whether the TRN matches the one on record.
        Use it when the supplier may be new or when another check found a problem."""
        return _safely(history)

    @tool
    def draft_supplier_query(issues: list[IssueCode]) -> str:
        """Draft a polite email asking the supplier for missing or unclear information.
        Use it only when the supplier must provide or confirm something, for example a
        missing TRN or invoice number. Do not use it for a clean invoice. Pass one or more
        issue codes. The draft is saved for an employee; nothing is sent."""

        def draft() -> ToolResult:
            query = draft_supplier_query_fn(llm, inv, issues)
            note = " (fixed template; the AI draft failed)" if query.used_template else ""
            return ToolResult(
                ok=True,
                summary=f"Draft email prepared for {len(query.issues)} issue(s){note}.",
                data=query.model_dump(),
            )

        return _safely(draft)

    # bad issue codes from the model come back as ok=false instead of an exception
    draft_supplier_query.handle_validation_error = _bad_arguments
    tools = [verify_calculations, search_duplicates, get_supplier_history, draft_supplier_query]
    assert tuple(t.name for t in tools) == TOOL_NAMES
    return tools
