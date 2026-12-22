"""Phase 11, scenario 8: start a flagged run, then die while a reviewer's decision is
being applied: at POINT, with os._exit (nothing closed, nothing flushed by us).

Usage: python tests/crash_helper.py DB CHECKPOINTS POINT
POINT: before_record | after_record | before_persist | after_persist
Prints "<run_id>" before the decision is sent. Uses the scripted fake model, not Ollama.
"""

import contextlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline import CLEAN
from test_resume import flagged_llm

from auditlens.agent import review
from auditlens.agent.checkpoint import open_checkpointer
from auditlens.pipeline import Pipeline

CRASHED = 3  # the exit code of a crash, so the test can tell it from a normal end
db, checkpoints, point = sys.argv[1:4]
real_append, real_transaction = review.append_review, review.transaction


def crash() -> None:
    os._exit(CRASHED)


def append_review(*args, **kwargs):
    """record_review's write to review_log."""
    if point == "before_record":
        crash()
    row = real_append(*args, **kwargs)
    if point == "after_record":  # committed, but the step is not finished
        crash()
    return row


@contextlib.contextmanager
def transaction(conn):
    """persist's one transaction: store the invoice and close the run."""
    if point == "before_persist":
        crash()
    with real_transaction(conn):
        yield
    if point == "after_persist":  # committed, but the step is not finished
        crash()


saver = open_checkpointer(checkpoints)
run = Pipeline(flagged_llm(), db, checkpointer=saver).run(CLEAN)
print(run.run_id, flush=True)
review.append_review, review.transaction = append_review, transaction
Pipeline(None, db, checkpointer=saver).resume(
    run.run_id, "sufian", "override_flag", "Total does not add up"
)
os._exit(0)  # not reached: every POINT crashes
