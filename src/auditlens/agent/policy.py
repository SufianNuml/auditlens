"""The policy gate: plain Python that runs after the agent and can only make things stricter.

It does not trust the agent's tool calls. It recomputes the hard facts itself (maths,
duplicates, missing fields, supplier history), so a model that skipped a check, ignored
a result or was tricked by the document cannot lower the decision.

Two outputs:
  final_decision  never looser than the agent's decision, and at least the minimum the
                  facts require (see RULES in docs/guardrails.md)
  needs_human     True when a person must look before anything else happens; the
                  reasons are listed in human_reasons
"""

import sqlite3

from pydantic import BaseModel

from auditlens.agent.state import AgentState
from auditlens.reader.validators import missing_fields
from auditlens.schemas import Decision, Invoice
from auditlens.tools.calculations import check_calculations
from auditlens.tools.duplicates import find_duplicates
from auditlens.tools.supplier_history import supplier_history

SEVERITY: dict[str, int] = {"clear": 0, "request_info": 1, "flag": 2}
MIN_CONFIDENCE = 0.6


class Override(BaseModel):
    reason: str
    from_decision: Decision | None  # None: the agent gave no valid recommendation
    to_decision: Decision


class GateResult(BaseModel):
    final_decision: Decision
    overrides: list[Override]
    needs_human: bool
    human_reasons: list[str]
    unsupported_evidence: list[str]  # cited by the agent, but no such tool ran


def at_least(current: Decision, minimum: Decision) -> Decision:
    return current if SEVERITY[current] >= SEVERITY[minimum] else minimum


def policy_gate(
    state: AgentState,
    conn_ro: sqlite3.Connection,
    file_hash: str,
    min_confidence: float = MIN_CONFIDENCE,
) -> GateResult:
    inv = Invoice.model_validate(state["invoice"])
    rec = state["recommendation"]
    human: list[str] = []
    overrides: list[Override] = []

    if rec is None:
        decision: Decision = "flag"
        overrides.append(
            Override(
                reason="the agent gave no valid recommendation",
                from_decision=None,
                to_decision="flag",
            )
        )
        human.append(f"no recommendation: {state.get('finalize_error') or 'unknown reason'}")
    else:
        decision = rec["decision"]

    def apply(reason: str, minimum: Decision) -> None:
        nonlocal decision
        new = at_least(decision, minimum)
        if new != decision:
            overrides.append(Override(reason=reason, from_decision=decision, to_decision=new))
            decision = new

    # --- facts recomputed in code: they set a minimum decision -----------------------
    calc = check_calculations(inv)
    if not calc.passed:
        apply(f"calculation issues found: {'; '.join(calc.issues)}", "flag")
    if calc.not_checked:
        human.append(f"calculations not fully checked: {', '.join(calc.not_checked)} missing")

    dups = find_duplicates(conn_ro, inv, file_hash)
    if dups.matches:
        first = dups.matches[0]
        apply(f"possible duplicate of invoice {first.invoice_number} ({first.reason})", "flag")

    missing = missing_fields(inv)
    mandatory = [f for f in missing if f != "line_items"]
    if mandatory:
        apply(f"mandatory fields missing or invalid: {', '.join(mandatory)}", "request_info")
    if "line_items" in missing:
        human.append("no line items: the lines could not be checked")

    if hits := state["preflight"].get("injection_hits"):
        # the scan is a warning; the flag does not depend on what the model made of it
        apply(f"possible prompt injection in the document ({', '.join(hits)})", "flag")

    history = supplier_history(conn_ro, inv)
    if history.trn_matches is False:
        apply("the TRN differs from the one on record for this supplier", "flag")
    if history.is_new_supplier:
        human.append("new supplier: no earlier invoices on record")
    elif history.matched_by == "trn":
        human.append("supplier recognised by TRN only: the name differs from the record")

    # --- facts about the run: a person must look --------------------------------------
    if ungrounded := state["preflight"].get("ungrounded_amounts"):
        human.append(f"amounts not printed in the PDF text: {', '.join(ungrounded)}")
    if state["step_limit_hit"]:
        human.append("the step budget ran out before the agent finished")
    if state["stop_reason"] == "repeated_call":
        # a model stuck on the same call is confused; its answer needs a second look
        human.append("the agent repeated a tool call and was stopped by loop protection")
    if state["tool_errors"]:
        failed = sorted({e["tool"] for e in state["tool_errors"]})
        human.append(f"tool errors: {', '.join(failed)}")

    unsupported: list[str] = []
    if rec is not None:
        if rec["confidence"] < min_confidence:
            human.append(f"low confidence: {rec['confidence']:.2f}")
        ran = {name for name, _ in state["tool_calls_made"]}
        unsupported = [e for e in rec["evidence"] if e not in ran]
        if rec["decision"] == "clear" and not any(e in ran for e in rec["evidence"]):
            human.append("clear without evidence from a tool that ran")

    needs_human = decision != "clear" or bool(overrides) or bool(human)
    return GateResult(
        final_decision=decision,
        overrides=overrides,
        needs_human=needs_human,
        human_reasons=human,
        unsupported_evidence=unsupported,
    )


def gate_failed(state: AgentState, exc: Exception) -> GateResult:
    """If the gate itself breaks, fail closed: flag and send to a person."""
    rec = state["recommendation"]
    before = rec["decision"] if rec else None
    overrides = (
        []
        if before == "flag"
        else [Override(reason="the policy gate failed", from_decision=before, to_decision="flag")]
    )
    return GateResult(
        final_decision="flag",
        overrides=overrides,
        needs_human=True,
        human_reasons=[f"the policy gate failed: {type(exc).__name__}: {exc}"[:300]],
        unsupported_evidence=[],
    )
