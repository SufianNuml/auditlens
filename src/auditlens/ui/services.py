"""What the app builds once, and what each browser session remembers.

Streamlit runs the whole page script again on every click. Anything expensive or
stateful is built once per app process with @st.cache_resource:

  checkpointer  the paused runs live here; a new one per click is the classic bug (every
                click would open the file again and leak connections)
  model client  the Ollama chat client (it connects only when asked something)
  db path       the schema is created once, if missing

Database connections are NOT cached: each action opens its own (Pipeline does) and closes
it. SQLite connections are cheap, and one connection must not be shared between
Streamlit's threads. The checkpointer may be shared: SqliteSaver locks around every call.

st.session_state holds what belongs to one browser tab: the current run id and the
reviewer's name.
"""

from dataclasses import dataclass
from pathlib import Path

import httpx
import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver

from auditlens.agent.checkpoint import close_checkpointer, open_checkpointer
from auditlens.config import settings
from auditlens.db.repo import init_db
from auditlens.llm import make_chat
from auditlens.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[3]  # the project folder

# st.session_state keys and their starting values
SESSION_DEFAULTS = {
    "run_id": None,  # the run shown on the Investigate page
    "reviewer": "",  # typed once, used for every decision in this tab
}


def project_path(path: str | Path) -> str:
    """Relative paths in the settings are relative to the project folder, not to
    wherever streamlit was started from (else a second, empty database appears)."""
    path = Path(path)
    return str(path if path.is_absolute() else ROOT / path)


@dataclass(frozen=True)
class Services:
    """What the app's pages share: database path, checkpointer, model and upload folder."""

    db_path: str
    checkpointer: SqliteSaver
    llm: object
    upload_dir: str

    def pipeline(self, on_entry=None, on_stage=None) -> Pipeline:
        """A Pipeline for one action. Cheap: it only holds references; it opens its
        database connections when it runs and closes them after."""
        return Pipeline(
            self.llm,
            self.db_path,
            on_entry=on_entry,
            checkpointer=self.checkpointer,
            on_stage=on_stage,
        )

    def close(self) -> None:
        """Close the checkpoint database."""
        close_checkpointer(self.checkpointer)


def build_services(
    db_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    llm=None,
    upload_dir: str | Path | None = None,
) -> Services:
    """Plain function (testable without Streamlit). The app calls get_services()."""
    db = project_path(db_path or settings.db_path)
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    init_db(db)  # creates missing tables only; existing data is kept
    saver = open_checkpointer(project_path(checkpoint_path or settings.checkpoint_path))
    return Services(
        db_path=db,
        checkpointer=saver,
        llm=llm or make_chat(),
        upload_dir=project_path(upload_dir or settings.upload_dir),
    )


@st.cache_resource(show_spinner="Starting AuditLens...", on_release=Services.close)
def get_services() -> Services:
    """Built once per app process and shared by every session and every rerun. A run
    whose decision was recorded just before the app stopped is finished first."""
    services = build_services()
    services.pipeline().recover()
    return services


def init_session() -> None:
    """Give this browser tab its starting values, without overwriting what it has."""
    for key, value in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def widget_key(*parts) -> str:
    """A stable, unique widget key, e.g. widget_key("approve", run_id). Needed for
    widgets created in loops: two buttons with the same label and no key collide."""
    return "-".join(str(p) for p in parts)


@st.cache_data(ttl=15, show_spinner=False)
def model_status(base_url: str = settings.ollama_base_url, model: str = settings.ollama_model):
    """(ok, message) for the start page. Checked at most every 15 seconds, not per click."""
    try:
        reply = httpx.get(f"{base_url}/api/tags", timeout=2)
        reply.raise_for_status()
        names = {m["name"] for m in reply.json().get("models", [])}
    except (httpx.HTTPError, ValueError):
        return False, (
            f"The local model is not running at {base_url}. Start it with: ollama serve "
            "(if it runs, check OLLAMA_BASE_URL)"
        )
    if model not in names:
        return False, f"Ollama runs, but the model is missing. Get it with: ollama pull {model}"
    return True, f"Local model ready: {model}"
