import json
import sys
from datetime import datetime
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from auditlens.agent.graph import make_graph
from auditlens.agent.run import investigate, latest_draft
from auditlens.agent.trace import MAX_TEXT, Trace, describe, events_for
from auditlens.db.repo import connect, create_run, load_run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import CLEAR, FakeChat, asks, call, gate_for, start_state, tools_for
from seed_db import seed
from test_agent_state import make_invoice


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    """A seeded database of its own: these tests write agent_runs rows."""
    path = str(tmp_path_factory.mktemp("trace") / "runs.db")
    seed(path)
    return path


@pytest.fixture
def conns(db):
    ro, rw = connect(db, read_only=True), connect(db)
    yield ro, rw
    ro.close()
    rw.close()


def run_saved(fake: FakeChat, conns, max_steps: int = 8, **invoice_changes):
    ro, rw = conns
    inv = make_invoice(**invoice_changes)
    graph = make_graph(fake, tools_for(inv, ro), gate_for(ro), max_steps=max_steps)
    run_id = create_run(rw, "inv.pdf", "0" * 64)
    seen = []
    final = investigate(graph, start_state(inv), rw, run_id, "fake-model", on_entry=seen.append)
    return final, load_run(rw, run_id), seen


def events(trace: list[dict]) -> list[str]:
    return [e["event"] for e in trace]


# --- the saved run -------------------------------------------------------------


def test_trace_is_saved_in_order(conns):
    fake = FakeChat([asks(call("verify_calculations")), asks(call("search_duplicates"))])
    _, run, _ = run_saved(fake, conns)
    trace = run["trace_json"]
    assert events(trace) == [
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "stop",
        "recommendation",
        "policy_gate",
    ]
    assert [e["node"] for e in trace] == [
        "agent",
        "tools",
        "agent",
        "tools",
        "agent",
        "finalize",
        "policy_gate",
    ]
    assert [e["seq"] for e in trace] == [1, 2, 3, 4, 5, 6, 7]
    assert trace[0]["tool"] == "verify_calculations"
    assert trace[1] | {"at": None, "elapsed_s": None} == {
        "seq": 2,
        "at": None,
        "elapsed_s": None,
        "node": "tools",
        "event": "tool_result",
        "tool": "verify_calculations",
        "ok": True,
        "summary": "No calculation issues found.",
        "error": None,
    }
    assert trace[4]["reason"] == "no_more_tools"
    assert trace[5]["decision"] == "clear"


def test_trace_has_utc_timestamps_that_do_not_go_back(conns):
    _, run, _ = run_saved(FakeChat([asks(call("verify_calculations"))]), conns)
    times = [datetime.fromisoformat(e["at"]) for e in run["trace_json"]]
    assert all(t.utcoffset().total_seconds() == 0 for t in times)
    assert times == sorted(times)
    elapsed = [e["elapsed_s"] for e in run["trace_json"]]
    assert elapsed == sorted(elapsed)
    assert elapsed[0] >= 0


def test_run_columns_hold_the_agent_answer(conns):
    _, run, _ = run_saved(FakeChat([asks(call("verify_calculations"))]), conns)
    assert run["status"] == "investigating"  # the gate and the review decide the rest
    assert run["final_decision"] == "clear"  # known supplier, clean invoice: gate agrees
    gate = run["overrides_json"]
    assert {k: gate[k] for k in ("overrides", "needs_human", "human_reasons")} == {
        "overrides": [],
        "needs_human": False,
        "human_reasons": [],
    }
    assert gate["unsupported_evidence"] == []
    # recorded since Phase 10: the gate's checks and the pre-flight facts
    assert [c["name"] for c in gate["checks"]] == [
        "calculations",
        "duplicates",
        "required_fields",
        "supplier",
        "injection",
    ]
    assert {c["status"] for c in gate["checks"]} == {"pass"}
    assert gate["preflight"]["missing_fields"] == []
    assert run["raw_decision"] == "clear"
    assert run["confidence"] == CLEAR.confidence
    assert run["reasoning"] == "Maths correct."
    assert run["steps"] == 2
    assert run["model"] == "fake-model"
    assert run["draft_email"] is None
    assert run["error"] is None


def test_drafted_email_is_saved(conns):
    fake = FakeChat([asks(call("draft_supplier_query", issues=["missing_trn"]))])
    _, run, _ = run_saved(fake, conns, supplier_trn=None)
    assert "Could you please send your TRN?" in run["draft_email"]
    call_entry = run["trace_json"][0]
    assert call_entry["args"] == {"issues": ["missing_trn"]}


def test_live_entries_are_the_saved_entries(conns):
    _, run, seen = run_saved(FakeChat([asks(call("verify_calculations"))]), conns)
    assert seen == run["trace_json"]


def test_step_limit_appears_in_the_trace(conns):
    fake = FakeChat([asks(call("verify_calculations")), asks(call("search_duplicates"))])
    _, run, _ = run_saved(fake, conns, max_steps=1)
    assert events(run["trace_json"]) == [
        "tool_call",
        "tool_result",
        "step_limit",
        "recommendation",
        "policy_gate",
    ]


def test_repeated_call_shows_the_call_that_was_not_run(conns):
    fake = FakeChat([asks(call("verify_calculations")), asks(call("verify_calculations"))])
    _, run, _ = run_saved(fake, conns)
    trace = run["trace_json"]
    assert events(trace) == [
        "tool_call",
        "tool_result",
        "tool_call",
        "stop",
        "recommendation",
        "policy_gate",
    ]
    assert trace[3]["reason"] == "repeated_call"


def test_failed_tool_is_in_the_trace(conns):
    fake = FakeChat([asks(call("approve_payment"))])
    _, run, _ = run_saved(fake, conns)
    result = run["trace_json"][1]
    assert result["event"] == "tool_result"
    assert result["ok"] is False
    assert "approve_payment" in result["error"]


def test_missing_recommendation_is_in_the_trace(conns):
    _, run, _ = run_saved(FakeChat(finals=[None, None]), conns)
    assert run["trace_json"][-2]["event"] == "no_recommendation"
    assert run["final_decision"] == "flag"  # the gate never leaves a run without a decision
    assert run["raw_decision"] is None
    assert run["confidence"] is None
    assert run["reasoning"] is None


def test_crash_saves_the_trace_so_far_and_marks_the_run(conns):
    ro, rw = conns
    inv = make_invoice()
    fake = FakeChat([asks(call("verify_calculations"))], finals=[ConnectionError("ollama down")])
    graph = make_graph(fake, tools_for(inv, ro), gate_for(ro))
    run_id = create_run(rw, "inv.pdf", "0" * 64)
    with pytest.raises(ConnectionError):
        investigate(graph, start_state(inv), rw, run_id, "fake-model")
    run = load_run(rw, run_id)
    assert run["status"] == "error"
    assert run["error"] == "ConnectionError: ollama down"
    assert run["finished_at"] is not None
    assert events(run["trace_json"]) == ["tool_call", "tool_result", "stop"]


# --- trace building ----------------------------------------------------------------


def test_made_up_arguments_are_kept_but_clipped():
    """The trace shows what the model really sent, but a huge blob is cut short."""
    huge = {"invoice": {"notes": "x" * 2000}}
    reply = AIMessage(content="", tool_calls=[call("verify_calculations", **huge)])
    [entry] = events_for("agent", {"messages": [reply], "steps": 1})
    assert isinstance(entry["args"], str)
    assert len(entry["args"]) == MAX_TEXT
    assert entry["args"].endswith("...")
    small = AIMessage(content="", tool_calls=[call("verify_calculations", note="hi")])
    assert events_for("agent", {"messages": [small]})[0]["args"] == {"note": "hi"}


@pytest.mark.parametrize(
    ("content", "status", "ok", "error"),
    [
        ('{"ok": true, "summary": "fine", "data": {}}', "success", True, None),
        ('{"ok": false, "summary": "x", "error": "boom"}', "success", False, "boom"),
        ("not json", "success", False, "not json"),
        ('{"summary": "no ok key"}', "success", False, '{"summary": "no ok key"}'),
        ("Error: unknown tool", "error", False, "Error: unknown tool"),
    ],
)
def test_tool_result_entries(content, status, ok, error):
    message = ToolMessage(content=content, tool_call_id="1", name="t", status=status)
    [entry] = events_for("tools", {"messages": [message]})
    assert (entry["ok"], entry["error"]) == (ok, error)


def test_unknown_node_is_recorded_not_dropped():
    """Nodes added in later phases still leave a trace entry."""
    assert events_for("later_node", {"x": {}}) == [{"event": "update", "keys": ["x"]}]
    trace = Trace()
    assert trace.add("later_node", None)[0]["keys"] == []


def test_review_nodes_have_their_own_events():
    review = {"reviewer": "sufian", "decision": "override_clear", "reason": "Phoned supplier"}
    assert events_for("human_review", {"review": review}) == [{"event": "review", **review}]
    assert events_for("record_review", {}) == [{"event": "review_recorded"}]
    assert events_for("persist", {}) == [{"event": "stored"}]


def test_a_resumed_trace_carries_on_numbering():
    first = Trace()
    first.add("finalize", {"recommendation": None, "finalize_error": "bad"})
    resumed = Trace(first.entries)
    added = resumed.add("record_review", None)
    assert added[0]["seq"] == 2
    assert resumed.entries[0] == first.entries[0]


def test_trace_is_plain_json():
    trace = Trace()
    reply = AIMessage(content="ok", tool_calls=[])
    trace.add("agent", {"messages": [reply], "stop_reason": "no_more_tools"})
    trace.add("finalize", {"recommendation": CLEAR.model_dump()})
    assert json.loads(json.dumps(trace.entries)) == trace.entries


def test_describe_gives_one_readable_line_per_event():
    trace = Trace()
    trace.add("agent", {"messages": [asks(call("draft_supplier_query", issues=["missing_trn"]))]})
    trace.add("agent", {"step_limit_hit": True})
    trace.add("agent", {"messages": [AIMessage(content="")], "stop_reason": "no_more_tools"})
    trace.add(
        "tools",
        {
            "messages": [
                ToolMessage(content='{"ok": false, "error": "boom"}', tool_call_id="1", name="t")
            ]
        },
    )
    trace.add("finalize", {"recommendation": CLEAR.model_dump()})
    trace.add("finalize", {"recommendation": None, "finalize_error": "bad"})
    trace.add("later_node", {"x": 1})
    trace.add(
        "human_review", {"review": {"reviewer": "s", "decision": "override_flag", "reason": "TRN"}}
    )
    trace.add(
        "human_review",
        {"review": {"reviewer": "s", "decision": "approve_recommendation", "reason": None}},
    )
    trace.add("record_review", None)
    trace.add("persist", None)
    lines = [describe(e) for e in trace.entries]
    assert 'draft_supplier_query {"issues": ["missing_trn"]}' in lines[0]
    assert "step budget used up" in lines[1]
    assert "stops: no_more_tools" in lines[2]
    assert "FAILED: boom" in lines[3]
    assert "RECOMMENDATION clear" in lines[4] and "Maths correct." in lines[4]
    assert "NO RECOMMENDATION: bad" in lines[5]
    assert lines[6].endswith("update")
    assert lines[7].endswith("REVIEW by s: override_flag: TRN")
    assert lines[8].endswith("REVIEW by s: approve_recommendation")
    assert "review saved" in lines[9] and "result stored" in lines[10]


def test_latest_draft_picks_the_newest_successful_one():
    def result(ok, draft):
        body = {"ok": ok, "summary": "", "data": {"draft": draft}, "error": None if ok else "e"}
        return ToolMessage(content=json.dumps(body), tool_call_id="1", name="draft_supplier_query")

    other = ToolMessage(content="{}", tool_call_id="2", name="verify_calculations")
    broken = ToolMessage(content="not json", tool_call_id="3", name="draft_supplier_query")
    assert latest_draft([result(True, "first"), result(True, "second"), other]) == "second"
    assert latest_draft([result(True, "first"), result(False, "bad"), broken]) == "first"
    assert latest_draft([other]) is None


def test_policy_gate_entry_is_recorded_and_described():
    update = {
        "final_decision": "flag",
        "overrides": [{"reason": "maths", "from_decision": "clear", "to_decision": "flag"}],
        "needs_human": True,
        "human_reasons": ["new supplier"],
        "unsupported_evidence": ["pre-flight facts"],
    }
    [entry] = events_for("policy_gate", update)
    assert entry == {"event": "policy_gate", **update}
    trace = Trace()
    trace.add("policy_gate", update)
    line = describe(trace.entries[0])
    assert "FINAL flag (needs a person)" in line
    assert "override: clear -> flag: maths" in line
    assert "human: new supplier" in line
    assert "evidence not from a tool: ['pre-flight facts']" in line
    quiet = {**update, "overrides": [], "needs_human": False, "human_reasons": []}
    quiet["unsupported_evidence"] = []
    trace.add("policy_gate", quiet)
    assert describe(trace.entries[1]).endswith("FINAL flag (no person needed)")
