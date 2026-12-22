"""The policy gate: plain Python that runs after the agent and can only make things stricter.

It does not trust the agent's tool calls. It recomputes the hard facts itself (maths,
duplicates, missing fields, supplier history), so a model that skipped a check, ignored
a result or was tricked by the document cannot lower the decision.

Outputs:
  final_decision  never looser than the agent's decision, and at least the minimum the
                  facts require (see RULES in docs/guardrails.md)
  needs_human     True when a person must look before anything else happens; the
                  reasons are listed in human_reasons
  checks          the facts it recomputed, as pass / warn / fail rows, recorded with the
                  run: the report shows what was known when the decision was made (a
                  duplicate search run later would find the invoice itself)
"""

import sqlite3
from typing import Literal

from pydantic import BaseModel, Field

from auditlens.agent.state import AgentState
from auditlens.reader.validators import missing_fields
from auditlens.schemas import Decision, Invoice
from auditlens.tools.calculations import check_calculations
from auditlens.tools.duplicates import find_duplicates
from auditlens.tools.supplier_history import supplier_history

SEVERITY: dict[str, int] = {"clear": 0, "request_info": 1, "flag": 2}
MIN_CONFIDENCE = 0.6


class Override(BaseModel):
    """One rule that raised the agent's decision: why, and from what to what."""

    reason: str
    from_decision: Decision | None  # None: the agent gave no valid recommendation
    to_decision: Decision


class Check(BaseModel):
    """One report row: a fact the gate checked itself, with pass, warn or fail."""

    name: Literal["calculations", "duplicates", "required_fields", "supplier", "injection"]
    status: Literal["pass", "warn", "fail"]  # warn: could not be fully checked, or unusual
    detail: str


class GateResult(BaseModel):
    """What the policy gate decided, and why."""

    final_decision: Decision
    overrides: list[Override]
    needs_human: bool
    human_reasons: list[str]
    unsupported_evidence: list[str]  # cited by the agent, but no such tool ran or it failed
    checks: list[Check] = Field(default_factory=list)  # empty if the gate itself failed


def check_rows(
    calc, dups, missing: list[str], history, hits: list[str], conflicts: list[str] = ()
) -> list[Check]:
    """The facts the gate used, one row each, in the order the report shows them."""
    rows = []
    if conflicts or calc.issues:
        stated = [f"the document states different amounts for {c}" for c in conflicts]
        detail = "; ".join([*stated, *calc.issues])
        rows.append(Check(name="calculations", status="fail", detail=detail))
    elif calc.not_checked:
        detail = f"not fully checked: {', '.join(calc.not_checked)} missing"
        rows.append(Check(name="calculations", status="warn", detail=detail))
    else:
        detail = "line totals, subtotal, VAT and total add up"
        rows.append(Check(name="calculations", status="pass", detail=detail))

    if dups.matches:
        first = dups.matches[0]
        detail = f"possible duplicate of invoice {first.invoice_number} ({first.reason})"
        rows.append(Check(name="duplicates", status="fail", detail=detail))
    elif dups.not_checked:
        detail = f"no copy found, but not checked: {', '.join(dups.not_checked)}"
        rows.append(Check(name="duplicates", status="warn", detail=detail))
    else:
        rows.append(Check(name="duplicates", status="pass", detail="no earlier copy found"))

    mandatory = [f for f in missing if f != "line_items"]
    if mandatory:
        detail = f"missing or invalid: {', '.join(mandatory)}"
        rows.append(Check(name="required_fields", status="fail", detail=detail))
    elif missing:
        rows.append(Check(name="required_fields", status="warn", detail="no line items"))
    else:
        detail = "supplier, TRN, number, date and amounts present"
        rows.append(Check(name="required_fields", status="pass", detail=detail))

    if history.trn_matches is False:
        detail = "the TRN differs from the one on record for this supplier"
        rows.append(Check(name="supplier", status="fail", detail=detail))
    elif history.is_new_supplier:
        detail = "new supplier: no earlier invoices on record"
        rows.append(Check(name="supplier", status="warn", detail=detail))
    elif history.matched_by == "trn":
        detail = "recognised by TRN only: the name differs from the record"
        rows.append(Check(name="supplier", status="warn", detail=detail))
    else:
        detail = (
            f"known supplier: {history.invoice_count} earlier invoice(s), "
            f"flagged {history.times_flagged} time(s)"
        )
        rows.append(Check(name="supplier", status="pass", detail=detail))

    if hits:
        detail = f"text that tries to instruct the reviewer: {', '.join(hits)}"
        rows.append(Check(name="injection", status="fail", detail=detail))
    else:
        detail = "no instructions to the reviewer found"
        rows.append(Check(name="injection", status="pass", detail=detail))
    return rows


def at_least(current: Decision, minimum: Decision) -> Decision:
    """The stricter of two decisions."""
    return current if SEVERITY[current] >= SEVERITY[minimum] else minimum


def policy_gate(
    state: AgentState,
    conn_ro: sqlite3.Connection,
    file_hash: str,
    min_confidence: float = MIN_CONFIDENCE,
) -> GateResult:
    """Recompute the facts in code and set the final decision, never looser than the agent's."""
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
    # read from the PDF text, so a misleading extraction cannot hide it (scenario 6)
    if conflicts := state["preflight"].get("conflicting_amounts"):
        apply(f"the document states different amounts for {'; '.join(conflicts)}", "flag")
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
    tool_lines, unsupported = tool_reasons(state)
    human += tool_lines
    if rec is not None and rec["confidence"] < min_confidence:
        human.append(f"low confidence: {rec['confidence']:.2f}")

    needs_human = decision != "clear" or bool(overrides) or bool(human)
    return GateResult(
        final_decision=decision,
        overrides=overrides,
        needs_human=needs_human,
        human_reasons=human,
        unsupported_evidence=unsupported,
        checks=check_rows(
            calc,
            dups,
            missing,
            history,
            hits or [],
            state["preflight"].get("conflicting_amounts") or [],
        ),
    )


def tool_reasons(state: AgentState) -> tuple[list[str], list[str]]:
    """Reasons for a person that come from the run itself, and the cited evidence that no
    working tool supports. Needs no database, so a failed gate still reports them.

    Evidence counts only from a tool that worked. In a real run the duplicate search
    failed and the model still wrote "No duplicates found (search_duplicates, despite
    database error)" (docs/failure_scenarios.md, scenario 4).
    """
    reasons: list[str] = []
    failed_tools = {e["tool"] for e in state["tool_errors"]}
    if failed_tools:
        reasons.append(f"tool errors: {', '.join(sorted(failed_tools))}")
    rec = state["recommendation"]
    if rec is None:
        return reasons, []
    worked = {name for name, _ in state["tool_calls_made"]} - failed_tools
    unsupported = [e for e in rec["evidence"] if e not in worked]
    if cited_failed := sorted({e for e in rec["evidence"] if e in failed_tools}):
        reasons.append(f"the agent cited a tool that failed as evidence: {', '.join(cited_failed)}")
    if rec["decision"] == "clear" and not any(e in worked for e in rec["evidence"]):
        reasons.append("clear without evidence from a tool that worked")
    return reasons, unsupported


def gate_failed(state: AgentState, exc: Exception) -> GateResult:
    """If the gate itself breaks, fail closed: flag and send to a person."""
    rec = state["recommendation"]
    before = rec["decision"] if rec else None
    overrides = (
        []
        if before == "flag"
        else [Override(reason="the policy gate failed", from_decision=before, to_decision="flag")]
    )
    # what the run itself shows still counts: in the real run of scenario 4 the tools
    # had failed too, and the agent had cited them
    tool_lines, unsupported = tool_reasons(state)
    return GateResult(
        final_decision="flag",
        overrides=overrides,
        needs_human=True,
        human_reasons=[f"the policy gate failed: {type(exc).__name__}: {exc}"[:300], *tool_lines],
        unsupported_evidence=unsupported,
    )
