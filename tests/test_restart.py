"""Phase 9 step 6: a run that waits for a person survives the process that started it.

Process 1 starts a flagged run and exits abruptly (os._exit, nothing closed). New
processes then use the real command-line tool (scripts/review.py) to find the run in the
queue, refuse a bad decision, and resume it. Nothing is shared but the two files.
"""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "tests" / "restart_helper.py"
REVIEW = ROOT / "scripts" / "review.py"


def python(*args, check=True) -> subprocess.CompletedProcess:
    done = subprocess.run(
        [sys.executable, *map(str, args)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        cwd=ROOT,
    )
    if check and done.returncode != 0:
        raise AssertionError(done.stderr)
    return done


@pytest.fixture
def files(tmp_path, seeded_db_path):
    db = tmp_path / "audit.db"
    db.write_bytes(Path(seeded_db_path).read_bytes())
    return db, tmp_path / "checkpoints.db"


def review(files, *args, check=True):
    db, checkpoints = files
    return python(REVIEW, "--db", db, "--checkpoints", checkpoints, *args, check=check)


def review_rows(db, run_id) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        return conn.execute(
            "SELECT reviewer, decision, reason FROM review_log WHERE run_id = ?", (run_id,)
        ).fetchall()
    finally:
        conn.close()


def test_a_waiting_run_survives_a_killed_process(files):
    db, checkpoints = files
    run_id, status = python(HELPER, db, checkpoints).stdout.split()
    assert status == "awaiting_review"

    # a new process: the run is in the queue
    assert run_id in review(files, "queue").stdout

    # a bad decision is refused, and the run keeps waiting
    refused = review(
        files, "decide", run_id, "--reviewer", "sufian", "--decision", "override_clear", check=False
    )
    assert refused.returncode != 0 and "needs a reason" in refused.stderr
    assert run_id in review(files, "queue").stdout
    assert review_rows(db, run_id) == []

    # the decision is applied once
    done = review(
        files,
        "decide",
        run_id,
        "--reviewer",
        "sufian",
        "--decision",
        "override_flag",
        "--reason",
        "Total does not add up",
    )
    assert "completed" in done.stdout
    assert review_rows(db, run_id) == [("sufian", "override_flag", "Total does not add up")]
    assert run_id not in review(files, "queue").stdout

    # and only once
    again = review(
        files,
        "decide",
        run_id,
        "--reviewer",
        "someone",
        "--decision",
        "approve_recommendation",
        check=False,
    )
    assert again.returncode != 0 and "not awaiting review" in again.stderr
    assert len(review_rows(db, run_id)) == 1

    record = json.loads(review(files, "show", run_id).stdout)
    assert record["status"] == "completed" and record["outcome"] == "flag"
    assert record["review"]["reviewer"] == "sufian"
    assert record["stored_invoice"]["status"] == "flagged"
