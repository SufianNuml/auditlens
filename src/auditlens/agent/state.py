"""What the graph carries from node to node, and the pre-flight facts it starts with."""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from auditlens.agent.prompts import build_task
from auditlens.reader.injection import looks_like_injection
from auditlens.reader.validators import conflicting_amounts, missing_fields, ungrounded_amounts
from auditlens.schemas import Invoice
from auditlens.tools.supplier_query import IssueCode

# Missing fields the supplier must fix, written as draft_supplier_query issue codes.
# line_items and supplier_name have no code: they are checked, not asked for.
ISSUE_FOR_FIELD: dict[str, IssueCode] = {
    "supplier_trn": "missing_trn",
    "supplier_trn_invalid_format": "invalid_trn",
    "invoice_number": "missing_invoice_number",
    "invoice_date": "missing_invoice_date",
    "subtotal": "missing_amounts",
    "vat_amount": "missing_amounts",
    "total": "missing_amounts",
}


class Preflight(BaseModel):
    """Facts computed by plain code before the agent starts. The model cannot change them."""

    missing_fields: list[str]
    supplier_must_provide: list[IssueCode]
    ungrounded_amounts: list[str]
    injection_hits: list[str]  # pattern names from reader/injection.py; a warning only
    # the document states different amounts for one field ("total: 1890.00 / 2140.00")
    conflicting_amounts: list[str] = []


def build_preflight(inv: Invoice, text: str) -> Preflight:
    """The facts code works out before the agent starts (see Preflight)."""
    missing = missing_fields(inv)
    codes = sorted({ISSUE_FOR_FIELD[f] for f in missing if f in ISSUE_FOR_FIELD})
    return Preflight(
        missing_fields=missing,
        supplier_must_provide=codes,
        ungrounded_amounts=ungrounded_amounts(inv, text),
        injection_hits=looks_like_injection(text),
        conflicting_amounts=conflicting_amounts(text),
    )


# no_more_tools: the model stopped on its own. step_limit: the step budget ran out.
# repeated_call: the model asked for a tool call it had already made (loop protection).
StopReason = Literal["no_more_tools", "step_limit", "repeated_call"]


class AgentState(TypedDict):
    """Everything the graph carries from node to node for one investigation."""

    messages: Annotated[list, add_messages]
    invoice: dict  # validated extraction (the agent sees this, not the raw PDF)
    preflight: dict  # Preflight.model_dump()
    tool_calls_made: list  # [tool name, args as JSON] pairs, used for loop protection
    steps: int
    step_limit_hit: bool
    tool_errors: list  # {"tool", "error"} for each tool result with ok=false
    stop_reason: StopReason | None  # why the agent loop ended
    recommendation: dict | None  # Recommendation.model_dump()
    finalize_error: str | None  # set when no valid recommendation could be produced
    # set by the policy gate (agent/policy.py); never looser than the agent's decision
    final_decision: str | None
    overrides: list  # Override.model_dump() for each rule that raised the decision
    needs_human: bool | None
    human_reasons: list  # why a person must look
    unsupported_evidence: list  # tools the agent cited that never ran, or failed
    checks: list  # Check.model_dump() for each fact the gate recomputed
    review: dict | None  # the reviewer's decision (Phase 9)


def initial_state(inv: Invoice, preflight: Preflight) -> AgentState:
    """Every key set, so no node has to guess a default. Plain JSON values only, so the
    state can be saved by the checkpointer later."""
    invoice = inv.model_dump(mode="json")
    facts = preflight.model_dump()
    return AgentState(
        messages=[HumanMessage(content=build_task(invoice, facts))],
        invoice=invoice,
        preflight=facts,
        tool_calls_made=[],
        steps=0,
        step_limit_hit=False,
        tool_errors=[],
        stop_reason=None,
        recommendation=None,
        finalize_error=None,
        final_decision=None,
        overrides=[],
        needs_human=None,
        human_reasons=[],
        unsupported_evidence=[],
        checks=[],
        review=None,
    )
