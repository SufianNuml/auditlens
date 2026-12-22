"""Phase 9 step 2: after the gate, a run either is stored straight away or pauses for a
person; the reviewer's decision is recorded once and the run is closed.

The real tools, gate and database run; only the model is fake.
"""

import shutil
import sys
from functools import partial
from pathlib import Path

import pytest
from langgraph.types import Command
from pydantic import ValidationError

from auditlens.agent.checkpoint import close_checkpointer, open_checkpointer, thread_config
from auditlens.agent.graph import graph_step_limit, make_graph
from auditlens.agent.policy import policy_gate
from auditlens.agent.review import (
    REVIEW_CHOICES,
    ReviewDecision,
    RunStore,
    make_persist,
    outcome,
    review_request,
)
from auditlens.agent.run import investigate
from auditlens.db.repo import connect, create_run, load_run
from auditlens.tools import RunContext, build_tools

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import (
    FILE_HASH,
    DraftLLM,
    FakeChat,
    asks,
    call,
    gate_for,
    start_state,
    tools_for,
)
from test_agent_state import make_invoice
from test_stopping import endless

MODEL = "fake-model"


@pytest.fixture
def db(seeded_db_path, tmp_path):
    """A private copy of the seeded database: these tests write to it."""
    path = str(tmp_path / "audit.db")
    shutil.copy(seeded_db_path, path)
    return path


@pytest.fixture
def conns(db):
    rw, ro = connect(db), connect(db, read_only=True)
    yield rw, ro
    ro.close()
    rw.close()


@pytest.fixture
def saver(tmp_path):
    s = open_checkpointer(tmp_path / "checkpoints.db")
    yield s
    close_checkpointer(s)


class Case:
    """One investigation run through the full graph: start, then (maybe) resume."""

    def __init__(self, conns, saver, replies=None, file_hash=FILE_HASH, **invoice_changes):
        self.rw, self.ro = conns
        self.saver = saver
        self.file_hash = file_hash  # a different hash = a different PDF file
        self.inv = make_invoice(**invoice_changes)
        self.run_id = create_run(self.rw, "test.pdf", file_hash)
        self.replies = replies

    def graph(self, replies=None, **budget):
        fake = FakeChat(replies if replies is not None else [asks(call("verify_calculations"))])
        return make_graph(
            fake,
            build_tools(
                RunContext(invoice=self.inv, file_hash=self.file_hash, ungrounded_amounts=[]),
                self.ro,
                DraftLLM(),
            ),
            partial(policy_gate, conn_ro=self.ro, file_hash=self.file_hash),
            checkpointer=self.saver,
            store=RunStore(conn=self.rw, file_hash=self.file_hash),
            **budget,
        )

    def start(self, **budget) -> dict:
        return investigate(
            self.graph(self.replies, **budget), start_state(self.inv), self.rw, self.run_id, MODEL
        )

    def resume(self, **answer) -> dict:
        """As the review screen will: a new graph object (a restart), same thread id."""
        return self.graph([]).invoke(Command(resume=answer), thread_config(self.run_id))

    def run(self) -> dict:
        return load_run(self.rw, self.run_id)

    def reviews(self) -> list:
        rows = self.rw.execute(
            "SELECT reviewer, decision, reason FROM review_log WHERE run_id = ?", (self.run_id,)
        )
        return [tuple(r) for r in rows]

    def stored(self) -> list:
        rows = self.rw.execute("SELECT status FROM invoices WHERE file_hash = ?", (self.file_hash,))
        return [tuple(r) for r in rows]

    def pending(self) -> dict:
        """What the paused run is asking the reviewer now."""
        state = self.graph([]).get_state(thread_config(self.run_id))
        return [i.value for task in state.tasks for i in task.interrupts][-1]

    def waiting(self) -> bool:
        return self.graph([]).get_state(thread_config(self.run_id)).next == ("human_review",)


def supplier_counts(rw, name="gulf tech trading llc"):
    return tuple(
        rw.execute(
            "SELECT invoice_count, times_flagged FROM suppliers WHERE name_normalized = ?",
            (name,),
        ).fetchone()
    )


WRONG_TOTAL = {"total": "1060.00"}  # the gate flags it: needs a human


# --- the graph shape -------------------------------------------------------------


def test_the_review_needs_a_checkpointer(conns):
    rw, ro = conns
    inv = make_invoice()
    with pytest.raises(ValueError, match="checkpointer"):
        make_graph(FakeChat(), tools_for(inv, ro), gate_for(ro), store=RunStore(rw, FILE_HASH))


def test_without_a_store_the_graph_ends_after_the_gate(conns):
    _rw, ro = conns
    inv = make_invoice()
    nodes = set(make_graph(FakeChat(), tools_for(inv, ro), gate_for(ro)).get_graph().nodes)
    assert not nodes & {"human_review", "record_review", "persist"}


def test_with_a_store_the_full_flow_is_wired(case_graph_nodes):
    assert {"policy_gate", "human_review", "record_review", "persist"} <= case_graph_nodes


@pytest.fixture
def case_graph_nodes(conns, saver):
    return set(Case(conns, saver).graph().get_graph().nodes)


# --- a run that needs no person ---------------------------------------------------


def test_clean_run_is_stored_without_a_pause(conns, saver):
    case = Case(conns, saver)
    before = supplier_counts(case.rw)
    final = case.start()
    assert final["needs_human"] is False, final["human_reasons"]
    assert case.run()["status"] == "completed"
    assert case.run()["finished_at"] is not None
    assert case.stored() == [("cleared",)]
    assert case.reviews() == []
    assert supplier_counts(case.rw) == (before[0] + 1, before[1])
    assert not case.waiting()


# --- a run that needs a person ----------------------------------------------------


def test_flagged_run_pauses_and_writes_nothing_yet(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    final = case.start()
    assert final["needs_human"] is True
    assert final["final_decision"] == "flag"
    assert case.run()["status"] == "awaiting_review"
    assert case.run()["final_decision"] == "flag"  # the audit fields are saved already
    assert case.waiting()
    assert case.reviews() == []
    assert case.stored() == []


def test_the_pause_shows_the_reviewer_what_was_decided(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    request = case.pending()
    assert "error" not in request
    assert request["recommendation"] == "flag"
    assert request["raw_decision"] == "clear"
    assert request["invoice"]["total"] == "1060.00"
    assert request["overrides"] and request["reasons"] == ["Maths correct."]


def test_resume_records_one_review_and_closes_the_run(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    before = supplier_counts(case.rw)
    case.start()
    case.resume(reviewer="sufian", decision="approve_recommendation")
    assert case.reviews() == [("sufian", "approve_recommendation", None)]
    assert case.run()["status"] == "completed"
    assert case.stored() == [("flagged",)]
    assert supplier_counts(case.rw) == (before[0] + 1, before[1] + 1)
    assert not case.waiting()


def test_override_clear_stores_the_invoice_as_cleared(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    case.resume(reviewer="sufian", decision="override_clear", reason="Supplier confirmed")
    assert case.reviews() == [("sufian", "override_clear", "Supplier confirmed")]
    assert case.stored() == [("cleared",)]


def test_request_info_stores_no_invoice(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    case.resume(reviewer="sufian", decision="request_info")
    assert case.run()["status"] == "completed"
    assert case.reviews() == [("sufian", "request_info", None)]
    assert case.stored() == []


def test_a_bad_decision_is_refused_and_the_run_keeps_waiting(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    case.resume(reviewer="sufian", decision="override_clear", reason="   ")
    assert case.waiting()
    assert "needs a reason" in case.pending()["error"]
    assert case.reviews() == []
    assert case.run()["status"] == "awaiting_review"
    # a second bad answer: still waiting, still nothing written
    case.resume(reviewer="", decision="approve_recommendation")
    assert case.waiting() and case.reviews() == []
    # the reviewer corrects it: accepted, recorded once
    case.resume(reviewer="sufian", decision="override_clear", reason="Credit note seen")
    assert case.reviews() == [("sufian", "override_clear", "Credit note seen")]
    assert case.run()["status"] == "completed"


def test_a_second_resume_changes_nothing(conns, saver):
    case = Case(conns, saver, **WRONG_TOTAL)
    case.start()
    case.resume(reviewer="sufian", decision="approve_recommendation")
    case.resume(reviewer="someone", decision="override_clear", reason="try again")
    assert case.reviews() == [("sufian", "approve_recommendation", None)]
    assert case.stored() == [("flagged",)]


# --- persist ----------------------------------------------------------------------


def test_an_invoice_already_stored_is_not_stored_again(conns, saver):
    first = Case(conns, saver)
    first.start()
    second = Case(conns, saver)  # same file hash: the gate flags it as a duplicate
    second.start()
    second.resume(reviewer="sufian", decision="override_clear", reason="testing")
    assert second.stored() == [("cleared",)]  # still only the first one
    (stored_id,) = first.rw.execute(
        "SELECT id FROM invoices WHERE file_hash = ?", (FILE_HASH,)
    ).fetchone()
    assert second.run()["duplicate_of"] == stored_id
    assert first.run()["duplicate_of"] is None


def test_persist_run_twice_stores_once(conns, saver):
    """A rerun after a crash (the commit happened, the checkpoint did not) is harmless."""
    case = Case(conns, saver)
    final = case.start()
    before = supplier_counts(case.rw)
    persist = make_persist(RunStore(case.rw, FILE_HASH))
    persist(final, thread_config(case.run_id))
    assert case.stored() == [("cleared",)]
    assert supplier_counts(case.rw) == before
    assert case.run()["duplicate_of"] is None  # not mistaken for a copy of itself


def test_full_budget_run_still_fits_the_step_cap(conns, saver):
    """The review nodes add one node run to the first call; the cap allows exactly it."""
    case = Case(conns, saver, replies=endless(), **WRONG_TOTAL)
    final = case.start(max_steps=3)
    assert final["stop_reason"] == "step_limit"
    assert case.run()["status"] == "awaiting_review"
    assert graph_step_limit(3, with_review=True) == graph_step_limit(3) + 1


# --- the decision rules -------------------------------------------------------------


def test_the_four_choices():
    assert set(REVIEW_CHOICES) == {
        "approve_recommendation",
        "override_clear",
        "override_flag",
        "request_info",
    }


@pytest.mark.parametrize(
    ("review", "expected"),
    [
        (None, "flag"),
        ({"decision": "approve_recommendation"}, "flag"),
        ({"decision": "override_clear"}, "clear"),
        ({"decision": "override_flag"}, "flag"),
        ({"decision": "request_info"}, "request_info"),
    ],
)
def test_outcome(review, expected):
    assert outcome("flag", review) == expected


@pytest.mark.parametrize(
    "answer",
    [
        {"reviewer": "", "decision": "approve_recommendation"},
        {"reviewer": "   ", "decision": "approve_recommendation"},
        {"reviewer": "a", "decision": "approve"},
        {"reviewer": "a", "decision": "override_flag"},
        {"reviewer": "a", "decision": "override_clear", "reason": ""},
        {"reviewer": "a", "decision": "approve_recommendation", "extra": 1},
        {"reviewer": "a" * 101, "decision": "approve_recommendation"},
        {"reviewer": "a", "decision": "override_flag", "reason": "x" * 1001},
    ],
)
def test_bad_decisions_are_refused(answer):
    with pytest.raises(ValidationError):
        ReviewDecision.model_validate(answer)


def test_names_and_reasons_are_trimmed():
    d = ReviewDecision(reviewer="  sufian ", decision="override_flag", reason=" odd TRN ")
    assert (d.reviewer, d.reason) == ("sufian", "odd TRN")


def test_review_request_without_a_recommendation():
    state = {
        "invoice": {},
        "recommendation": None,
        "final_decision": "flag",
        "overrides": [],
        "human_reasons": ["no recommendation"],
    }
    assert review_request(state)["reasons"] == []
    assert review_request(state)["raw_decision"] is None
