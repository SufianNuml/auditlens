"""Phase 10 step 2: what the app builds once (st.cache_resource) and what each browser
tab keeps (st.session_state). The app is run headless with Streamlit's AppTest."""

import dataclasses
import sqlite3

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import auditlens.ui.services as services_module
from auditlens.config import settings
from auditlens.ui.services import (
    ROOT,
    build_services,
    get_services,
    model_status,
    project_path,
    widget_key,
)


@pytest.fixture
def app_files(tmp_path, monkeypatch):
    """Point the app at temporary files: tests never touch data/auditlens.db."""
    patched = dataclasses.replace(
        settings,
        db_path=str(tmp_path / "app.db"),
        checkpoint_path=str(tmp_path / "checkpoints.db"),
    )
    monkeypatch.setattr(services_module, "settings", patched)
    get_services.clear()
    yield tmp_path
    get_services.clear()


@pytest.fixture
def opened(monkeypatch):
    """Count how often a checkpointer is opened."""
    calls = []
    real = services_module.open_checkpointer

    def counting(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(services_module, "open_checkpointer", counting)
    return calls


def app_script():
    """A page that uses the services and has a button, like the real pages."""
    import streamlit as st

    from auditlens.ui.services import get_services, init_session

    services = get_services()
    init_session()
    st.session_state.setdefault("ids", []).append(id(services))
    if st.button("Investigate", key="go"):
        st.session_state.run_id = "run-1"


# --- built once ---------------------------------------------------------------------


def test_many_clicks_open_one_checkpointer(app_files, opened):
    """The classic bug: a new checkpointer on every rerun. Every click is a rerun."""
    app = AppTest.from_function(app_script).run()
    for _ in range(3):
        app.button(key="go").click().run()
    app.run()
    assert not app.exception
    assert len(opened) == 1
    assert len(set(app.session_state["ids"])) == 1  # the same object on all 5 runs
    assert len(app.session_state["ids"]) == 5


def test_two_browser_tabs_share_the_services(app_files, opened):
    first = AppTest.from_function(app_script).run()
    second = AppTest.from_function(app_script).run()
    assert len(opened) == 1
    assert first.session_state["ids"] == second.session_state["ids"]


def test_clearing_the_cache_closes_the_checkpointer(app_files):
    services = get_services()
    services.checkpointer.conn.execute("SELECT 1")
    get_services.clear()
    with pytest.raises(sqlite3.ProgrammingError):  # closed
        services.checkpointer.conn.execute("SELECT 1")


def test_services_create_the_schema_in_a_new_database(tmp_path):
    services = build_services(tmp_path / "new.db", tmp_path / "cp.db", llm=object())
    try:
        conn = sqlite3.connect(services.db_path)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
        conn.close()
        assert {"suppliers", "invoices", "agent_runs", "review_log"} <= tables
        pipeline = services.pipeline()
        assert pipeline.checkpointer is services.checkpointer  # resumable runs
        assert pipeline.db_path == services.db_path
    finally:
        services.close()


def test_relative_paths_are_inside_the_project():
    """Started from another folder, the app still uses the project's database."""
    assert project_path("data/auditlens.db") == str(ROOT / "data" / "auditlens.db")
    assert (ROOT / "pyproject.toml").exists()


# --- per browser tab ----------------------------------------------------------------


def test_session_starts_empty_and_keeps_its_values(app_files):
    app = AppTest.from_function(app_script).run()
    assert app.session_state["run_id"] is None and app.session_state["reviewer"] == ""
    app.session_state["reviewer"] = "sufian"
    app.button(key="go").click().run()
    assert app.session_state["run_id"] == "run-1"
    assert app.session_state["reviewer"] == "sufian"  # not reset by the rerun


def test_widget_keys_are_unique_per_run():
    assert widget_key("approve", "run-1") == "approve-run-1"
    assert widget_key("approve", "run-1") != widget_key("approve", "run-2")


# --- the model check ------------------------------------------------------------------


class Reply:
    def __init__(self, models):
        self.models = models

    def raise_for_status(self):
        pass

    def json(self):
        return {"models": [{"name": m} for m in self.models]}


@pytest.mark.parametrize(
    ("answer", "ok", "words"),
    [
        (httpx.ConnectError("refused"), False, "ollama serve"),
        (Reply(["llama3:8b"]), False, f"ollama pull {settings.ollama_model}"),
        (Reply([settings.ollama_model]), True, "ready"),
    ],
)
def test_model_status(monkeypatch, answer, ok, words):
    def fake_get(url, timeout):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(services_module.httpx, "get", fake_get)
    model_status.clear()
    try:
        got_ok, message = model_status()
    finally:
        model_status.clear()
    assert got_ok is ok and words in message
