"""Phase 6 step 4: every way an agent run can end, one test group per row of the table.

| Condition                      | What happens                                         |
|--------------------------------|------------------------------------------------------|
| Model stops calling tools      | normal exit to finalize (stop_reason no_more_tools)  |
| Step budget reached (8)        | step_limit_hit set; forced exit to finalize          |
| Identical tool call repeated   | loop protection; forced exit to finalize             |
| Tool returns an error          | recorded in tool_errors; the run goes on             |

Whatever the reason, finalize runs exactly once and the run ends.
"""

import sys
from itertools import combinations
from pathlib import Path

import pytest
from langgraph.errors import GraphRecursionError

from auditlens.agent import graph as graph_module
from auditlens.config import settings
from auditlens.db.repo import connect

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import FakeChat, asks, call, gate_for, run, start_state, tool_messages, tools_for
from test_agent_state import make_invoice


@pytest.fixture
def conn(seeded_db_path):
    c = connect(seeded_db_path, read_only=True)
    yield c
    c.close()


NO_GATE = None  # make_graph only stores the gate; these tests never run the graph

CODES = ["missing_trn", "invalid_trn", "missing_invoice_number", "missing_invoice_date"]


def endless() -> list:
    """A model that never stops on its own and never repeats itself: each turn asks for
    a draft with a different set of issue codes (15 different turns)."""
    sets = [list(c) for n in range(1, 5) for c in combinations(CODES, n)]
    return [asks(call("draft_supplier_query", issues=s)) for s in sets]


# --- row 1: the model stops calling tools ------------------------------------------


def test_normal_exit(conn):
    state = run(FakeChat([asks(call("verify_calculations"))]), conn)
    assert state["stop_reason"] == "no_more_tools"
    assert state["step_limit_hit"] is False
    assert state["recommendation"] is not None


# --- row 2: the step budget ------------------------------------------------------


def test_default_budget_is_eight_steps(conn):
    assert settings.max_agent_steps == 8
    fake = FakeChat(endless())
    state = run(fake, conn)
    assert state["steps"] == 8
    assert len(fake.prompts) == 8  # the model was asked 8 times, not 9
    assert len(tool_messages(state)) == 8  # the 8th turn's tool still ran
    assert state["step_limit_hit"] is True
    assert state["stop_reason"] == "step_limit"
    assert len(fake.final_prompts) == 1


@pytest.mark.parametrize("budget", [1, 3, 15])
def test_any_budget_ends_with_step_limit_not_a_crash(conn, budget):
    """A budget of 15 would crash on LangGraph's old default cap of 25 node runs."""
    state = run(FakeChat(endless()), conn, max_steps=budget)
    assert state["steps"] == budget
    assert state["stop_reason"] == "step_limit"


def test_langgraph_cap_is_sized_from_the_budget():
    compiled = graph_module.make_graph(FakeChat(), [], NO_GATE, max_steps=8)
    assert compiled.config["recursion_limit"] == graph_module.graph_step_limit(8) == 20


def test_langgraph_cap_is_tight(conn, monkeypatch):
    """One node run less than our formula and a full-budget run breaks: so the formula
    leaves exactly one spare step and would expose a node that runs too often."""
    monkeypatch.setattr(graph_module, "graph_step_limit", lambda n, with_review=False: 2 * n + 2)
    with pytest.raises(GraphRecursionError):
        run(FakeChat(endless()), conn, max_steps=3)


def test_budget_below_one_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        graph_module.make_graph(FakeChat(), [], NO_GATE, max_steps=0)


# --- row 3: identical call repeated ------------------------------------------------


def test_repeat_exit(conn):
    fake = FakeChat([asks(call("verify_calculations")), asks(call("verify_calculations"))])
    state = run(fake, conn)
    assert state["stop_reason"] == "repeated_call"
    assert state["steps"] == 2
    assert state["step_limit_hit"] is False
    assert len(tool_messages(state)) == 1
    assert state["recommendation"] is not None


def test_repeat_of_an_older_call_also_counts(conn):
    fake = FakeChat(
        [
            asks(call("verify_calculations")),
            asks(call("search_duplicates")),
            asks(call("verify_calculations")),
        ]
    )
    assert run(fake, conn)["stop_reason"] == "repeated_call"


# --- row 4: tool errors --------------------------------------------------------------


def test_tool_error_is_recorded_and_does_not_end_the_run(conn):
    fake = FakeChat([asks(call("no_such_tool")), asks(call("verify_calculations"))])
    state = run(fake, conn)
    assert [e["tool"] for e in state["tool_errors"]] == ["no_such_tool"]
    assert state["steps"] == 3  # the model got its turn after the error
    assert state["stop_reason"] == "no_more_tools"


# --- every run --------------------------------------------------------------------


@pytest.mark.parametrize(
    "replies",
    [
        [],
        [asks(call("verify_calculations")), asks(call("verify_calculations"))],
        endless(),
    ],
    ids=["no_more_tools", "repeated_call", "step_limit"],
)
def test_every_run_ends_with_one_finalize(conn, replies):
    fake = FakeChat(replies)
    state = run(fake, conn)
    assert state["stop_reason"] in {"no_more_tools", "repeated_call", "step_limit"}
    assert len(fake.final_prompts) == 1


def test_streaming_works_with_the_cap(conn):
    """The Phase 6 trace uses graph.stream; the cap must not break it."""
    inv = make_invoice()
    compiled = graph_module.make_graph(
        FakeChat([asks(call("verify_calculations"))]), tools_for(inv, conn), gate_for(conn)
    )
    updates = compiled.stream(start_state(inv), stream_mode="updates")
    assert [node for update in updates for node in update] == [
        "agent",
        "tools",
        "agent",
        "finalize",
        "policy_gate",
    ]
