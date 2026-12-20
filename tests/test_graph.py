"""The graph with a scripted fake model: routing, stopping, loop protection, tool errors.

The fake model and helpers are in agent_fakes.py.
"""

import json
import sys
from pathlib import Path

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from auditlens.agent.graph import answered_only, tool_error
from auditlens.agent.prompts import FINAL_REQUEST, SYSTEM_PROMPT
from auditlens.db.repo import connect

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import CLEAR, FakeChat, asks, call, run, tool_messages


@pytest.fixture
def conn(seeded_db_path):
    c = connect(seeded_db_path, read_only=True)
    yield c
    c.close()


# --- normal runs --------------------------------------------------------------


def test_model_that_calls_no_tool_goes_straight_to_finalize(conn):
    state = run(FakeChat(), conn)
    assert state["stop_reason"] == "no_more_tools"
    assert state["steps"] == 1
    assert tool_messages(state) == []
    assert state["recommendation"] == CLEAR.model_dump()
    assert state["finalize_error"] is None


def test_tools_run_and_results_go_back_to_the_model(conn):
    fake = FakeChat([asks(call("verify_calculations")), asks(call("search_duplicates"))])
    state = run(fake, conn)
    results = tool_messages(state)
    assert [m.name for m in results] == ["verify_calculations", "search_duplicates"]
    assert json.loads(results[0].content)["ok"] is True
    assert state["tool_calls_made"] == [["verify_calculations", "{}"], ["search_duplicates", "{}"]]
    assert state["steps"] == 3
    assert state["tool_errors"] == []
    # the model saw the first tool's result before its second turn
    assert any(isinstance(m, ToolMessage) for m in fake.prompts[1])


def test_several_calls_in_one_turn_all_run(conn):
    fake = FakeChat([asks(call("verify_calculations"), call("get_supplier_history"))])
    state = run(fake, conn)
    assert [m.name for m in tool_messages(state)] == ["verify_calculations", "get_supplier_history"]
    assert state["steps"] == 2


def test_draft_supplier_query_gets_its_issue_codes(conn):
    fake = FakeChat([asks(call("draft_supplier_query", issues=["missing_trn"]))])
    state = run(fake, conn, supplier_trn=None)
    [result] = tool_messages(state)
    data = json.loads(result.content)
    assert data["ok"] is True
    assert data["data"]["issues"] == ["missing_trn"]


def test_every_model_turn_starts_with_the_system_prompt(conn):
    fake = FakeChat([asks(call("verify_calculations"))])
    run(fake, conn)
    assert len(fake.prompts) == 2
    for prompt in fake.prompts:
        assert isinstance(prompt[0], SystemMessage)
        assert prompt[0].content == SYSTEM_PROMPT
        assert isinstance(prompt[1], HumanMessage)  # the task


def test_model_gets_all_four_tools(conn):
    fake = FakeChat()
    run(fake, conn)
    assert fake.bound == [
        "verify_calculations",
        "search_duplicates",
        "get_supplier_history",
        "draft_supplier_query",
    ]


# --- stopping conditions --------------------------------------------------------


def test_step_budget_stops_the_loop(conn):
    fake = FakeChat(
        [
            asks(call("verify_calculations")),
            asks(call("search_duplicates")),
            asks(call("get_supplier_history")),
        ]
    )
    state = run(fake, conn, max_steps=2)
    assert state["steps"] == 2
    assert state["step_limit_hit"] is True
    assert state["stop_reason"] == "step_limit"
    assert len(fake.prompts) == 2  # no third model call
    assert [m.name for m in tool_messages(state)] == ["verify_calculations", "search_duplicates"]
    assert state["recommendation"] is not None  # finalize still runs


def test_repeated_call_stops_the_loop_without_running_it_again(conn):
    fake = FakeChat([asks(call("verify_calculations")), asks(call("verify_calculations"))])
    state = run(fake, conn)
    assert state["stop_reason"] == "repeated_call"
    assert state["step_limit_hit"] is False
    assert [m.name for m in tool_messages(state)] == ["verify_calculations"]


def test_repeat_with_made_up_arguments_still_counts_as_a_repeat(conn):
    """The tool takes no arguments, so invented ones do not make the call new."""
    fake = FakeChat(
        [
            asks(call("search_duplicates", invoice={"total": "1050"})),
            asks(call("search_duplicates", invoice_number="INV-1")),
        ]
    )
    state = run(fake, conn)
    assert state["stop_reason"] == "repeated_call"
    assert len(tool_messages(state)) == 1


def test_same_tool_with_different_real_arguments_is_not_a_repeat(conn):
    fake = FakeChat(
        [
            asks(call("draft_supplier_query", issues=["missing_trn"])),
            asks(call("draft_supplier_query", issues=["missing_invoice_number"])),
        ]
    )
    state = run(fake, conn, supplier_trn=None, invoice_number=None)
    assert state["stop_reason"] == "no_more_tools"
    assert len(tool_messages(state)) == 2


def test_finalize_never_sees_a_tool_call_without_its_result(conn):
    fake = FakeChat([asks(call("verify_calculations")), asks(call("verify_calculations"))])
    run(fake, conn)
    [prompt] = fake.final_prompts
    calls = {c["id"] for m in prompt if isinstance(m, AIMessage) for c in m.tool_calls}
    results = {m.tool_call_id for m in prompt if isinstance(m, ToolMessage)}
    assert calls == results
    assert prompt[-1].content == FINAL_REQUEST


# --- tool errors ----------------------------------------------------------------


def test_unknown_tool_is_recorded_as_an_error_and_the_run_goes_on(conn):
    fake = FakeChat([asks(call("approve_payment")), asks(call("verify_calculations"))])
    state = run(fake, conn)
    assert [e["tool"] for e in state["tool_errors"]] == ["approve_payment"]
    assert state["stop_reason"] == "no_more_tools"
    assert state["recommendation"] is not None


def test_tool_that_fails_is_recorded(seeded_db_path):
    broken = connect(seeded_db_path, read_only=True)
    broken.close()  # the duplicate search will fail on a closed connection
    fake = FakeChat([asks(call("search_duplicates"))])
    state = run(fake, broken)
    [error] = state["tool_errors"]
    assert error["tool"] == "search_duplicates"
    assert "ProgrammingError" in error["error"]


def test_invalid_issue_code_is_recorded(conn):
    fake = FakeChat([asks(call("draft_supplier_query", issues=["send_bank_details"]))])
    state = run(fake, conn)
    [error] = state["tool_errors"]
    assert error["tool"] == "draft_supplier_query"
    assert "missing_trn" in error["error"]  # tells the model the allowed codes


@pytest.mark.parametrize(
    ("content", "status", "expected"),
    [
        ('{"ok": true, "summary": "fine"}', "success", None),
        ('{"ok": false, "summary": "x", "error": "boom"}', "success", "boom"),
        ('{"ok": false, "summary": "x"}', "success", "the tool reported a failure"),
        ('{"summary": "no ok key"}', "success", "the tool reported a failure"),
        ("[1, 2]", "success", "the tool reported a failure"),
        ("not json", "success", "the tool returned unreadable output"),
        ("Error: tool not found", "error", "Error: tool not found"),
    ],
)
def test_tool_error(content, status, expected):
    message = ToolMessage(content=content, tool_call_id="1", name="t", status=status)
    error = tool_error(message)
    assert (error and error["error"]) == expected


# --- finalize -------------------------------------------------------------------


def test_invalid_recommendation_is_retried_with_feedback(conn):
    fake = FakeChat(finals=[OutputParserException("bad json"), CLEAR])
    state = run(fake, conn)
    assert state["recommendation"] == CLEAR.model_dump()
    assert "invalid" in fake.final_prompts[1][-1].content


def test_dict_answer_is_accepted(conn):
    state = run(FakeChat(finals=[CLEAR.model_dump()]), conn)
    assert state["recommendation"] == CLEAR.model_dump()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"decision": "approve", "confidence": 0.9, "reasons": [], "evidence": []},
        {"decision": "clear", "confidence": 7, "reasons": [], "evidence": []},
    ],
)
def test_no_valid_recommendation_leaves_it_empty(conn, bad):
    """Never invent a decision: a run without one goes to a human (Phase 7)."""
    state = run(FakeChat(finals=[bad, bad]), conn)
    assert state["recommendation"] is None
    assert state["finalize_error"]


def test_connection_errors_are_not_swallowed(conn):
    fake = FakeChat(finals=[ConnectionError("ollama down")])
    with pytest.raises(ConnectionError):
        run(fake, conn)


# --- helpers ----------------------------------------------------------------------


def test_answered_only_drops_unrun_calls_but_keeps_text():
    ran = AIMessage(content="", tool_calls=[call("verify_calculations")])
    pending = AIMessage(content="Checking again.", tool_calls=[call("verify_calculations")])
    out = answered_only([HumanMessage(content="task"), ran, pending])
    assert out[1] is ran
    assert out[2].content == "Checking again."
    assert out[2].tool_calls == []
    assert (
        answered_only([HumanMessage(content="t"), AIMessage(content="", tool_calls=[call("x")])])[
            -1
        ].content
        == "t"
    )
    assert answered_only([]) == []
