"""Saved graph state, so a run can pause for a person and resume later (Phase 9).

LangGraph writes a checkpoint after every node into its own SQLite file (CHECKPOINT_PATH,
data/checkpoints.db), kept apart from the audit database. Each investigation is one
"thread", and the thread id is the run id: the review screen resumes a run by its id.

The checkpoints hold the invoice fields and the agent's messages. The file stays on this
machine and is git-ignored (*.db), like the audit database.
"""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from auditlens.config import settings

MEMORY = ":memory:"


def open_checkpointer(path: str | Path = settings.checkpoint_path) -> SqliteSaver:
    """A checkpointer on its own SQLite file, tables created. Opened on request, not at
    import, so importing the package never creates a file.

    check_same_thread=False: Streamlit (Phase 10) runs each page action in a new thread;
    SqliteSaver locks around every write itself. Close it with close_checkpointer.
    """
    if str(path) != MEMORY:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def close_checkpointer(saver: SqliteSaver) -> None:
    """Close the checkpoint database connection."""
    saver.conn.close()


def thread_config(run_id: str) -> dict:
    """The config that ties one graph run to one investigation: thread id = run id."""
    if not run_id:
        raise ValueError("run_id is required: it is the checkpoint thread id")
    return {"configurable": {"thread_id": run_id}}
