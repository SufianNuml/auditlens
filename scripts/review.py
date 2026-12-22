"""Investigate invoices and review them from the command line (until the app exists).

Run:  python scripts/review.py investigate data/invoices/inv_02_calculation_error.pdf
      python scripts/review.py queue                       runs waiting for a person
      python scripts/review.py show RUN_ID                 the audit record of one run
      python scripts/review.py decide RUN_ID --reviewer sufian --decision override_flag \\
          --reason "Supplier confirmed the total is wrong"

Each command is a separate process: a run that waits for a person is read back from the
checkpoints (CHECKPOINT_PATH), so it survives closing the terminal or a restart.
Decisions: approve_recommendation, override_clear, override_flag (both need --reason),
request_info. Needs Ollama for "investigate" only, and a seeded database
(python scripts/seed_db.py). --db and --checkpoints point at other files, e.g. a copy.
"""

import argparse
import json
import sys
from pathlib import Path

import httpx
from pydantic import ValidationError

from auditlens.agent.checkpoint import close_checkpointer, open_checkpointer
from auditlens.agent.run import ReviewNotPending
from auditlens.agent.trace import describe
from auditlens.audit import audit_record
from auditlens.config import settings
from auditlens.db.repo import connect, list_runs
from auditlens.logging_setup import setup_logging
from auditlens.pipeline import Pipeline
from auditlens.reader.upload import UploadRejected

ROOT = Path(__file__).resolve().parents[1]


def show_entry(entry: dict) -> None:
    print(describe(entry), flush=True)


def pipeline(args, saver, llm=None) -> Pipeline:
    return Pipeline(llm, args.db, on_entry=show_entry, checkpointer=saver)


def cmd_investigate(args, saver) -> None:
    from auditlens.llm import make_chat  # only this command needs the model

    try:
        result = pipeline(args, saver, make_chat()).run(args.pdf)
    except UploadRejected as exc:
        sys.exit(f"rejected: {exc}")
    except (ConnectionError, httpx.TransportError) as exc:
        sys.exit(f"Cannot reach Ollama at {settings.ollama_base_url}: {exc}")
    print(f"\nrun {result.run_id}: {result.status}")
    if result.status == "awaiting_review":
        print(f"recommendation: {result.final_decision}")
        for reason in result.human_reasons:
            print(f"  needs a person: {reason}")
        for override in result.overrides:
            print(f"  gate override: {override['reason']}")
    elif result.error:
        print(f"error: {result.error}")


def cmd_queue(args, _saver) -> None:
    conn = connect(args.db, read_only=True)
    try:
        runs = list_runs(conn, "awaiting_review")
    finally:
        conn.close()
    if not runs:
        print("no runs waiting for review")
    # flagged first, then oldest first
    order = {"flag": 0, "request_info": 1, "clear": 2}
    for run in sorted(runs, key=lambda r: order.get(r["final_decision"], 0)):
        print(f"{run['id']}  {run['final_decision']:<12}  {run['file_name']}  {run['created_at']}")


def cmd_show(args, _saver) -> None:
    conn = connect(args.db, read_only=True)
    try:
        record = audit_record(conn, args.run_id)
    except LookupError as exc:
        sys.exit(str(exc))
    finally:
        conn.close()
    record.pop("trace")
    print(json.dumps(record, indent=2, ensure_ascii=False, default=str))


def cmd_decide(args, saver) -> None:
    try:
        run = pipeline(args, saver).resume(args.run_id, args.reviewer, args.decision, args.reason)
    except ValidationError as exc:
        sys.exit("refused: " + "; ".join(e["msg"] for e in exc.errors()))
    except (LookupError, ReviewNotPending) as exc:
        sys.exit(f"refused: {exc}")
    print(f"run {run['id']}: {run['status']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default=str(ROOT / settings.db_path))
    parser.add_argument("--checkpoints", default=str(ROOT / settings.checkpoint_path))
    parser.add_argument("--json-logs", action="store_true", help="JSON log lines on stderr")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("investigate", help="run the agent on one PDF")
    p.add_argument("pdf")
    sub.add_parser("queue", help="list runs waiting for a person")
    p = sub.add_parser("show", help="print the audit record of a run")
    p.add_argument("run_id")
    p = sub.add_parser("decide", help="record a reviewer's decision and finish the run")
    p.add_argument("run_id")
    p.add_argument("--reviewer", required=True)
    p.add_argument("--decision", required=True)
    p.add_argument("--reason")
    args = parser.parse_args()

    if not Path(args.db).exists():
        sys.exit(f"no database at {args.db}: run python scripts/seed_db.py first")
    if args.json_logs:
        setup_logging()
    command = {
        "investigate": cmd_investigate,
        "queue": cmd_queue,
        "show": cmd_show,
        "decide": cmd_decide,
    }[args.command]
    saver = open_checkpointer(args.checkpoints)
    try:
        if args.command in ("queue", "decide"):
            for run_id in pipeline(args, saver).recover():
                print(f"run {run_id}: finished with the decision recorded before a crash")
        command(args, saver)
    finally:
        close_checkpointer(saver)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
