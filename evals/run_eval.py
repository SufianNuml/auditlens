"""Run the evaluation: every invoice of a split, several times, through the full pipeline.

Run from the project folder (needs Ollama):
    python evals/run_eval.py                           dev split, 3 repeats
    python evals/run_eval.py --ids inv_01 --repeats 1  a quick check on one invoice
    python evals/run_eval.py --split test --final      the frozen test split: once, at
                                                       the very end of Phase 8

Metrics and goals are defined in docs/evaluation.md and computed by
auditlens.evaluation. Each run starts from a fresh copy of the seeded database, so no
run can affect another. One model call at a time.
"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from seed_db import seed

from auditlens.agent.policy import MIN_CONFIDENCE
from auditlens.config import settings
from auditlens.db.repo import connect, load_run
from auditlens.evaluation import check_targets, fingerprints, make_row, scanned_check, summarize
from auditlens.labels import load_labels
from auditlens.llm import make_chat
from auditlens.logging_setup import setup_logging
from auditlens.pipeline import Pipeline

DATA = ROOT / "data"
RESULTS = ROOT / "evals" / "results"


def git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def ollama_info(model: str) -> dict:
    """The server version and the model's digest: the tag "qwen2.5:7b" can point to a
    different build after a re-pull, the digest cannot."""
    try:
        base = settings.ollama_base_url
        server = httpx.get(f"{base}/api/version", timeout=5).json().get("version")
        tags = httpx.get(f"{base}/api/tags", timeout=5).json().get("models", [])
        digest = next((m["digest"] for m in tags if m["name"] == model), None)
    except (httpx.HTTPError, ValueError):
        return {"ollama_version": None, "model_digest": None}
    return {"ollama_version": server, "model_digest": digest}


def run_metadata(label: str, split: str, repeats: int, ids: list[str], started) -> dict:
    """Everything needed to tell two results files apart (Phase 8 step 3)."""
    status = git("status", "--porcelain")
    return {
        "date": started.date().isoformat(),
        "started": started.isoformat(timespec="seconds"),
        "label": label,
        "split": split,
        "repeats": repeats,
        "ids": ids,
        "model": settings.ollama_model,
        **ollama_info(settings.ollama_model),
        "temperature": 0,
        "seed": settings.llm_seed,
        "timeout_s": settings.llm_timeout_s,
        "max_agent_steps": settings.max_agent_steps,
        "min_confidence": MIN_CONFIDENCE,
        **fingerprints(),
        "git_sha": git("rev-parse", "--short", "HEAD"),
        # uncommitted changes: git_sha alone does not describe the code, code_sha does
        "git_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in ("langchain-core", "langchain-ollama", "langgraph")
        },
    }


def results_path(label: str, started) -> Path:
    """evals/results/<date>_<label>.json; never overwrites an earlier file."""
    path = RESULTS / f"{started:%Y-%m-%d}_{label}.json"
    return path if not path.exists() else path.with_stem(f"{path.stem}_{started:%H%M%S}")


def run_all(
    llm, split: str, repeats: int, ids: list[str], workdir: Path, on_row=None
) -> list[dict]:
    """Every invoice of the split (or the chosen ids), `repeats` times each, in order.
    on_row(rows) is called after each run (to save progress)."""
    template = workdir / "seeded.db"
    seed(str(template))
    labels = [lb for lb in load_labels(DATA / "labels") if lb.split == split]
    if ids:
        labels = [lb for lb in labels if lb.file[:6] in ids]
    rows = []
    for label in labels:
        for rep in range(repeats):
            db = workdir / f"run_{len(rows)}.db"
            shutil.copyfile(template, db)  # fresh database for every run
            t0 = time.perf_counter()
            result = Pipeline(llm, str(db)).run(DATA / "invoices" / label.file)
            row = make_row(label, result, time.perf_counter() - t0, rep)
            conn = connect(str(db), read_only=True)
            row["trace"] = load_run(conn, result.run_id)["trace_json"]  # for error analysis
            conn.close()
            rows.append(row)
            if on_row:
                on_row(rows)
            print(
                f"  {label.file} rep {rep}: expected {row['expected']}, raw {row['raw']}, "
                f"final {row['final']}, tools {row['tools']}, {row['seconds']:.0f}s"
                + (f"  ERROR {row['error']}" if row["error"] else ""),
                flush=True,
            )
    return rows


def show(summary: dict, scanned: dict | None, goals: dict) -> None:
    print("\nmetric                       value     goal met")
    for key, value in summary.items():
        if key in ("confusion", "errors"):
            continue
        text = f"{value:.2f}" if isinstance(value, float) else str(value)
        met = {True: "yes", False: "NO", None: "n/a"}[goals[key]] if key in goals else ""
        print(f"  {key:26} {text:9} {met}")
    print("confusion (expected->final):", summary["confusion"])
    for line in summary["errors"]:
        print("  error:", line)
    if scanned:
        print(f"scanned: {scanned['passed']}/{scanned['runs']} stopped before the model")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ids", nargs="*", default=[], help="e.g. inv_01 inv_05 (dev only)")
    parser.add_argument("--final", action="store_true", help="required for the test split")
    parser.add_argument("--label", default=None, help="name for this run, e.g. baseline")
    parser.add_argument("--out", type=Path, help="results file (default evals/results/...)")
    parser.add_argument("--json-logs", action="store_true", help="JSON log lines on stderr")
    args = parser.parse_args()
    if args.json_logs:
        setup_logging()
    if args.split == "test" and (not args.final or args.ids):
        sys.exit("The test split runs once, whole, at the end: use --split test --final.")
    if args.repeats < 1:
        sys.exit("--repeats must be at least 1")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    started = datetime.now(UTC)
    label = args.split if args.label is None else args.label
    if not label.replace("-", "").replace("_", "").isalnum():
        sys.exit("--label may use letters, digits, - and _ only")
    out = args.out or results_path(label, started)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = run_metadata(label, args.split, args.repeats, args.ids, started)
    if meta["git_dirty"]:
        print("note: uncommitted changes; code_sha identifies the code in this run")

    def save(report: dict) -> None:
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"model {settings.ollama_model} | split {args.split} | repeats {args.repeats}")
    with tempfile.TemporaryDirectory(prefix="auditlens_eval_") as tmp:
        rows = run_all(
            make_chat(),
            args.split,
            args.repeats,
            args.ids,
            Path(tmp),
            on_row=lambda done: save({"meta": meta, "partial": True, "rows": done}),
        )

    agent_rows = [r for r in rows if r["scenario"] != "scanned"]
    scanned_rows = [r for r in rows if r["scenario"] == "scanned"]
    summary = summarize(agent_rows)
    scanned = scanned_check(scanned_rows) if scanned_rows else None
    goals = check_targets(summary)
    show(summary, scanned, goals)
    save(
        {
            "meta": meta,
            "partial": False,
            "summary": summary,
            "goals_met": goals,
            "scanned": scanned,
            "rows": rows,
        }
    )
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
