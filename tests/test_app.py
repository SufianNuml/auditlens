"""Phase 10: the Streamlit app. Pages are run headless with Streamlit's AppTest."""

import dataclasses
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import auditlens.ui.services as services_module
from auditlens.config import settings
from auditlens.db.repo import connect, create_run, update_run
from auditlens.ui.common import app_version

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
PAGES = sorted((APP / "pages").glob("*.py"))
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text("utf-8"))


@pytest.fixture(autouse=True)
def app_files(tmp_path, monkeypatch):
    """Temporary database and checkpoints, and no call to Ollama: tests never touch
    data/auditlens.db or need the model running."""
    patched = dataclasses.replace(
        settings,
        db_path=str(tmp_path / "app.db"),
        checkpoint_path=str(tmp_path / "checkpoints.db"),
    )
    monkeypatch.setattr(services_module, "settings", patched)
    monkeypatch.setattr(services_module, "model_status", lambda: (True, "Local model ready"))
    services_module.get_services.clear()
    yield patched
    services_module.get_services.clear()


def run_page(path: Path) -> AppTest:
    app = AppTest.from_file(str(path), default_timeout=30)
    app.run()
    return app


def test_the_planned_pages_exist():
    assert [p.name for p in PAGES] == [
        "1_Investigate.py",
        "2_Review_Queue.py",
        "3_History.py",
        "4_Evaluation.py",
    ]


@pytest.mark.parametrize("path", [APP / "main.py", *PAGES], ids=lambda p: p.stem)
def test_every_page_loads_and_shows_the_footer(path):
    app = run_page(path)
    assert not app.exception, app.exception
    assert app.title, "every page has a heading"
    footer = " ".join(c.value for c in app.caption)
    assert settings.ollama_model in footer and app_version() in footer


def test_the_upload_limit_matches_the_backend():
    """Streamlit refuses bigger files before they are held in memory."""
    assert CONFIG["server"]["maxUploadSize"] == settings.max_upload_mb


def test_the_app_is_local_and_sends_nothing():
    assert CONFIG["server"]["address"] == "localhost"
    assert CONFIG["browser"]["gatherUsageStats"] is False


def test_the_start_page_counts_runs_waiting_for_review(app_files):
    run_page(APP / "main.py")  # creates the database
    conn = connect(app_files.db_path)
    try:
        for status in ("awaiting_review", "awaiting_review", "completed"):
            update_run(conn, create_run(conn, "x.pdf", "0" * 64), status=status)
    finally:
        conn.close()
    app = run_page(APP / "main.py")
    assert app.metric[0].value == "2"


def test_the_start_page_says_when_the_model_is_down(monkeypatch):
    monkeypatch.setattr(
        services_module, "model_status", lambda: (False, "The local model is not running")
    )
    app = run_page(APP / "main.py")
    assert "not running" in app.error[0].value
