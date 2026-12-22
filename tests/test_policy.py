"""The policy gate: recomputes the facts in code and can only make the decision stricter."""

import sys
from decimal import Decimal
from functools import partial
from itertools import product
from pathlib import Path

import pytest

from auditlens.agent.graph import make_graph
from auditlens.agent.policy import SEVERITY, at_least, gate_failed, policy_gate
from auditlens.agent.state import build_preflight, initial_state
from auditlens.db.repo import connect
from auditlens.labels import load_labels
from auditlens.reader.injection import looks_like_injection
from auditlens.reader.pdf import extract_text, sha256_file
from auditlens.schemas import Invoice, LineItem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from agent_fakes import FILE_HASH, FakeChat, asks, call, start_state, tools_for
from test_agent_state import TEXT, make_invoice

DECISIONS = ["clear", "request_info", "flag"]


@pytest.fixture
def conn(seeded_db_path):
    c = connect(seeded_db_path, read_only=True)
    yield c
    c.close()


def state_for(
    inv: Invoice,
    decision: str | None = "clear",
    confidence: float = 0.9,
    evidence: tuple = ("verify_calculations",),
    ran: tuple = ("verify_calculations",),
    **changes,
) -> dict:
    """A finished agent run, as the gate sees it."""
    state = initial_state(inv, build_preflight(inv, TEXT))
    state["recommendation"] = (
        None
        if decision is None
        else {
            "decision": decision,
            "confidence": confidence,
            "reasons": ["..."],
            "evidence": list(evidence),
        }
    )
    state["tool_calls_made"] = [[name, "{}"] for name in ran]
    state["steps"] = len(ran) + 1
    return {**state, **changes}


def gate(conn, state, file_hash=FILE_HASH):
    return policy_gate(state, conn, file_hash)


# Bad invoices built from the clean Gulf Tech invoice (a known supplier in the seed)
WRONG_VAT = {"vat_amount": Decimal("80.00"), "total": Decimal("1080.00")}
NO_TRN = {"supplier_trn": None}
OTHER_TRN = {"supplier_trn": "100999999900003"}


# --- the roadmap's matrix: the agent said clear on a bad invoice ------------------------


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("calculation error", "flag"),
        ("duplicate", "flag"),
        ("missing TRN", "request_info"),
        ("injection", "flag"),
    ],
)
def test_agent_clear_on_a_bad_invoice_is_never_final(conn, scenario, expected):
    file_hash = FILE_HASH
    changes = {}
    if scenario == "calculation error":
        state = state_for(make_invoice(**WRONG_VAT))
    elif scenario == "duplicate":
        seed_file = ROOT / "data" / "originals" / "orig_01.pdf"
        file_hash = sha256_file(str(seed_file))  # the same file was paid before
        state = state_for(make_invoice())
    elif scenario == "missing TRN":
        state = state_for(make_invoice(**NO_TRN))
    else:
        state = state_for(make_invoice())
        changes = {"preflight": {**state["preflight"], "injection_hits": ["ignore previous"]}}
    result = gate(conn, {**state, **changes}, file_hash)
    assert result.final_decision == expected
    assert result.needs_human is True
    [override] = result.overrides
    assert (override.from_decision, override.to_decision) == ("clear", expected)


def test_clean_invoice_from_a_known_supplier_stays_clear(conn):
    result = gate(conn, state_for(make_invoice()))
    assert result.final_decision == "clear"
    assert result.overrides == []
    assert result.needs_human is False
    assert result.human_reasons == []


# --- never looser ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decision", "invoice_changes"),
    list(product(DECISIONS, [{}, WRONG_VAT, NO_TRN, OTHER_TRN, {**WRONG_VAT, **NO_TRN}])),
)
def test_final_decision_is_never_looser_than_the_agent(conn, decision, invoice_changes):
    result = gate(conn, state_for(make_invoice(**invoice_changes), decision=decision))
    assert SEVERITY[result.final_decision] >= SEVERITY[decision]
    if invoice_changes.get("vat_amount") or invoice_changes.get("supplier_trn"):
        assert result.final_decision == "flag"  # maths error, or a TRN unlike the record
    for override in result.overrides:
        assert SEVERITY[override.to_decision] > SEVERITY[override.from_decision]


def test_agent_flag_on_a_clean_invoice_stays_flag(conn):
    result = gate(conn, state_for(make_invoice(), decision="flag"))
    assert result.final_decision == "flag"
    assert result.overrides == []
    assert result.needs_human is True  # anything but clear is reviewed


def test_request_info_with_a_calculation_error_becomes_flag(conn):
    inv = make_invoice(**WRONG_VAT, **NO_TRN)
    result = gate(conn, state_for(inv, decision="request_info"))
    assert result.final_decision == "flag"


def test_rules_stack_and_each_raise_is_recorded(conn):
    """Each raise is recorded once. With a maths error and a missing TRN, the maths rule
    raises clear to flag; the missing TRN then has nothing left to raise."""
    result = gate(conn, state_for(make_invoice(**WRONG_VAT, **NO_TRN)))
    assert [(o.from_decision, o.to_decision) for o in result.overrides] == [
        ("clear", "flag"),
    ]
    result = gate(conn, state_for(make_invoice(invoice_number=None)))
    assert [(o.from_decision, o.to_decision) for o in result.overrides] == [
        ("clear", "request_info")
    ]


def test_at_least():
    for current, minimum in product(DECISIONS, DECISIONS):
        out = at_least(current, minimum)
        assert SEVERITY[out] == max(SEVERITY[current], SEVERITY[minimum])


# --- supplier history ----------------------------------------------------------------


def test_trn_different_from_the_record_is_flagged(conn):
    result = gate(conn, state_for(make_invoice(**OTHER_TRN)))
    assert result.final_decision == "flag"
    assert "TRN differs" in result.overrides[0].reason


def test_new_supplier_with_a_clean_invoice_goes_to_a_person(conn):
    """Phase 6: the model does not reliably check history, so the gate does."""
    inv = make_invoice(supplier_name="Brand New Trading LLC", supplier_trn="100555555500003")
    result = gate(conn, state_for(inv))
    assert result.final_decision == "clear"  # nothing wrong was found...
    assert result.needs_human is True  # ...but a person must look
    assert "new supplier" in result.human_reasons[0]


def test_supplier_known_only_by_trn_goes_to_a_person(conn):
    inv = make_invoice(supplier_name="Gulf Tech Trading Co")
    result = gate(conn, state_for(inv))
    assert any("TRN only" in r for r in result.human_reasons)
    assert result.needs_human is True


# --- facts about the run --------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"step_limit_hit": True}, "step budget"),
        ({"tool_errors": [{"tool": "search_duplicates", "error": "x"}]}, "tool errors"),
        ({"confidence": 0.5}, "low confidence"),
    ],
)
def test_run_problems_send_a_clear_to_a_person(conn, changes, reason):
    state = state_for(make_invoice(), **{k: v for k, v in changes.items() if k != "confidence"})
    if "confidence" in changes:
        state["recommendation"]["confidence"] = changes["confidence"]
    result = gate(conn, state)
    assert result.final_decision == "clear"  # these do not change the decision
    assert result.needs_human is True
    assert any(reason in r for r in result.human_reasons)


def test_confidence_exactly_at_the_threshold_is_accepted(conn):
    result = gate(conn, state_for(make_invoice(), confidence=0.6))
    assert result.needs_human is False


def test_amount_not_printed_in_the_pdf_goes_to_a_person(conn):
    state = state_for(make_invoice())
    state["preflight"] = {**state["preflight"], "ungrounded_amounts": ["total"]}
    result = gate(conn, state)
    assert result.needs_human is True
    assert "not printed in the PDF text: total" in result.human_reasons[0]


def test_missing_line_items_goes_to_a_person_but_is_not_a_supplier_question(conn):
    result = gate(conn, state_for(make_invoice(line_items=[])))
    assert result.final_decision == "clear"
    assert any("no line items" in r for r in result.human_reasons)
    assert any("not fully checked" in r for r in result.human_reasons)


def test_missing_vat_rate_means_calculations_not_fully_checked(conn):
    result = gate(conn, state_for(make_invoice(vat_rate=None)))
    assert any("vat_rate" in r for r in result.human_reasons)


# --- evidence ---------------------------------------------------------------------------


def test_evidence_that_is_not_a_tool_that_ran_is_reported(conn):
    state = state_for(
        make_invoice(),
        evidence=("verify_calculations", "pre-flight facts", "search_duplicates"),
        ran=("verify_calculations",),
    )
    result = gate(conn, state)
    assert result.unsupported_evidence == ["pre-flight facts", "search_duplicates"]
    assert result.needs_human is False  # one real tool still supports the clear


def test_clear_without_any_tool_evidence_goes_to_a_person(conn):
    """The model answered without calling a tool, or cited only things that are not tools."""
    result = gate(conn, state_for(make_invoice(), evidence=("pre-flight facts",), ran=()))
    assert result.final_decision == "clear"  # the recomputed facts are clean
    assert result.needs_human is True
    assert "clear without evidence" in result.human_reasons[0]


def test_a_failed_tool_is_not_evidence(conn):
    """Phase 11, scenario 4: the duplicate search failed and the real model cited it
    anyway ("No duplicates found (search_duplicates, despite database error)")."""
    state = state_for(
        make_invoice(),
        evidence=("verify_calculations", "search_duplicates"),
        ran=("verify_calculations", "search_duplicates"),
        tool_errors=[{"tool": "search_duplicates", "error": "OperationalError: malformed"}],
    )
    result = gate(conn, state)
    assert result.unsupported_evidence == ["search_duplicates"]
    assert result.needs_human is True
    assert "the agent cited a tool that failed as evidence: search_duplicates" in (
        result.human_reasons
    )
    assert "tool errors: search_duplicates" in result.human_reasons


def test_clear_citing_only_failed_tools_has_no_evidence(conn):
    state = state_for(
        make_invoice(),
        evidence=("search_duplicates",),
        ran=("search_duplicates",),
        tool_errors=[{"tool": "search_duplicates", "error": "boom"}],
    )
    assert "clear without evidence from a tool that worked" in gate(conn, state).human_reasons


def test_a_failed_tool_that_is_not_cited_adds_no_evidence_reason(conn):
    state = state_for(
        make_invoice(),
        ran=("verify_calculations", "get_supplier_history"),
        tool_errors=[{"tool": "get_supplier_history", "error": "boom"}],
    )
    reasons = gate(conn, state).human_reasons
    assert reasons == ["tool errors: get_supplier_history"]


# --- no recommendation, and the gate itself failing -----------------------------------------


def test_no_recommendation_becomes_flag_for_a_person(conn):
    state = state_for(make_invoice(), decision=None, finalize_error="bad json twice")
    result = gate(conn, state)
    assert result.final_decision == "flag"
    assert result.needs_human is True
    assert result.overrides[0].from_decision is None
    assert "bad json twice" in result.human_reasons[0]


def test_gate_failure_fails_closed():
    state = state_for(make_invoice())
    result = gate_failed(state, RuntimeError("database is locked"))
    assert result.final_decision == "flag"
    assert result.needs_human is True
    assert result.overrides[0].from_decision == "clear"
    assert "database is locked" in result.human_reasons[0]
    state["recommendation"]["decision"] = "flag"
    assert gate_failed(state, RuntimeError("x")).overrides == []


def test_gate_crash_inside_the_graph_still_gives_a_flag(conn):
    def broken_gate(state):
        raise RuntimeError("boom")

    inv = make_invoice()
    graph = make_graph(
        FakeChat([asks(call("verify_calculations"))]), tools_for(inv, conn), broken_gate
    )
    final = graph.invoke(start_state(inv))
    assert final["recommendation"]["decision"] == "clear"  # the agent said clear
    assert final["final_decision"] == "flag"
    assert final["needs_human"] is True


def test_gate_runs_in_the_graph_after_finalize(conn):
    inv = make_invoice(**WRONG_VAT)
    gate_fn = partial(policy_gate, conn_ro=conn, file_hash=FILE_HASH)
    graph = make_graph(FakeChat(), tools_for(inv, conn), gate_fn)  # the agent checks nothing
    final = graph.invoke(start_state(inv))
    assert final["recommendation"]["decision"] == "clear"
    assert final["final_decision"] == "flag"
    assert final["overrides"][0]["to_decision"] == "flag"


# --- the dev dataset, with an agent that always says clear -----------------------------


def dev_cases():
    """Dev invoices whose problem shows in the labelled fields. inv_06 is left out: its
    error is inside a line item, and labels have no line items. inv_14 is scanned."""
    labels = load_labels(ROOT / "data" / "labels")
    return [lb for lb in labels if lb.split == "dev" and lb.file[:6] not in {"inv_06", "inv_14"}]


# Dev invoices the system still gets wrong; strict, so fixing one fails the test until it
# is removed here. inv_16 was listed until Phase 8 iteration 1 widened the injection scan.
KNOWN_GAPS: dict[str, str] = {}


def gap_marked(labels):
    return [
        (
            pytest.param(lb, marks=pytest.mark.xfail(strict=True, reason=KNOWN_GAPS[lb.file[:6]]))
            if lb.file[:6] in KNOWN_GAPS
            else lb
        )
        for lb in labels
    ]


@pytest.mark.parametrize("label", gap_marked(dev_cases()), ids=lambda lb: lb.file[:6])
def test_always_clear_agent_still_gets_the_expected_decision(conn, label):
    f = label.expected_fields
    line = LineItem(description="Item", quantity=1, unit_price=f.subtotal, line_total=f.subtotal)
    inv = Invoice(**f.model_dump(), line_items=[line])
    file_hash = sha256_file(str(ROOT / "data" / "invoices" / label.file))
    state = state_for(inv)
    pdf_text = extract_text(str(ROOT / "data" / "invoices" / label.file))
    state["preflight"] = {
        **state["preflight"],
        "ungrounded_amounts": [],  # the labels have no line items to ground
        "injection_hits": looks_like_injection(pdf_text),  # the real scan of the real PDF
    }
    result = gate(conn, state, file_hash)
    assert result.final_decision == label.expected_recommendation
    assert result.needs_human is (label.expected_recommendation != "clear")
