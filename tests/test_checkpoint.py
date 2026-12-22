"""Phase 9 step 1: the checkpointer saves graph state per run, and the state survives
closing the connection (a restart), with the money and date values unchanged."""

import sys
from pathlib import Path

import pytest

from auditlens.agent.checkpoint import (
    MEMORY,
    close_checkpointer,
    open_checkpointer,
    thread_config,
)
from auditlens.agent.graph import make_graph
from auditlens.db.repo import connect

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import FakeChat, asks, call, gate_for, start_state, tools_for
from test_agent_state import make_invoice


@pytest.fixture
def conn(seeded_db_path):
    c = connect(seeded_db_path, read_only=True)
    yield c
    c.close()


@pytest.fixture
def cp_path(tmp_path):
    return tmp_path / "sub" / "checkpoints.db"


def run_saved(conn, saver, run_id: str, **invoice_changes) -> dict:
    inv = make_invoice(**invoice_changes)
    fake = FakeChat([asks(call("verify_calculations"))])
    graph = make_graph(fake, tools_for(inv, conn), gate_for(conn), checkpointer=saver)
    return graph.invoke(start_state(inv), thread_config(run_id))


def saved_values(conn, saver, run_id: str) -> dict:
    """Read a run's saved state through a fresh graph, as a restarted process would."""
    graph = make_graph(FakeChat([]), [], gate_for(conn), checkpointer=saver)
    return graph.get_state(thread_config(run_id)).values


def test_open_creates_the_file_and_its_folder(cp_path):
    saver = open_checkpointer(cp_path)
    try:
        assert cp_path.exists()
        tables = {
            r[0] for r in saver.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"checkpoints", "writes"} <= tables
    finally:
        close_checkpointer(saver)


def test_memory_checkpointer_needs_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    saver = open_checkpointer(MEMORY)
    close_checkpointer(saver)
    assert list(tmp_path.iterdir()) == []


def test_thread_id_is_the_run_id():
    assert thread_config("run-42") == {"configurable": {"thread_id": "run-42"}}


@pytest.mark.parametrize("bad", ["", None])
def test_a_run_id_is_required(bad):
    with pytest.raises(ValueError, match="run_id is required"):
        thread_config(bad)


def test_graph_with_checkpointer_refuses_a_call_without_thread_id(conn):
    saver = open_checkpointer(MEMORY)
    try:
        inv = make_invoice()
        graph = make_graph(FakeChat([]), tools_for(inv, conn), gate_for(conn), checkpointer=saver)
        with pytest.raises(ValueError, match="thread_id"):
            graph.invoke(start_state(inv))
    finally:
        close_checkpointer(saver)


def test_the_finished_state_is_saved_under_the_run_id(conn, cp_path):
    saver = open_checkpointer(cp_path)
    try:
        final = run_saved(conn, saver, "run-1")
        saved = saved_values(conn, saver, "run-1")
        assert saved["final_decision"] == final["final_decision"]
        assert saved["stop_reason"] == "no_more_tools"
        assert saved["steps"] == final["steps"]
        assert len(saved["messages"]) == len(final["messages"])
        # one checkpoint per step, not only the last one
        history = list(saver.list(thread_config("run-1")))
        assert len(history) > 3
    finally:
        close_checkpointer(saver)


def test_state_survives_a_restart(conn, cp_path):
    """Close the connection (as if the app stopped), open the file again, read it back."""
    saver = open_checkpointer(cp_path)
    final = run_saved(conn, saver, "run-restart")
    close_checkpointer(saver)

    saver = open_checkpointer(cp_path)
    try:
        saved = saved_values(conn, saver, "run-restart")
        assert (
            saved["invoice"] == final["invoice"]
        )  # money and dates come back as the same exact strings
        assert saved["recommendation"] == final["recommendation"]
        assert saved["final_decision"] == final["final_decision"]
        assert [type(m) for m in saved["messages"]] == [type(m) for m in final["messages"]]
    finally:
        close_checkpointer(saver)


def test_runs_are_kept_apart(conn, cp_path):
    saver = open_checkpointer(cp_path)
    try:
        run_saved(conn, saver, "run-a", invoice_number="INV-A")
        run_saved(conn, saver, "run-b", invoice_number="INV-B")
        assert saved_values(conn, saver, "run-a")["invoice"]["invoice_number"] == "INV-A"
        assert saved_values(conn, saver, "run-b")["invoice"]["invoice_number"] == "INV-B"
        assert saved_values(conn, saver, "run-unknown") == {}
    finally:
        close_checkpointer(saver)
