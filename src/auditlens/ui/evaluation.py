"""The Evaluation page: show saved evals/results/*.json files (read only, testable).

Nothing is run from the app: an evaluation takes over an hour on a laptop GPU and is
started from the command line (python evals/run_eval.py).
"""

import json
from pathlib import Path

from auditlens.ui.services import ROOT

RESULTS = ROOT / "evals" / "results"

# (key in summary, label, how to show it); order of the table
METRICS = [
    ("decision_accuracy", "Decision accuracy", "pct"),
    ("false_clear_final", "False clears after the policy gate", "pct"),
    ("false_clear_raw_agent", "False clears by the agent alone", "pct"),
    ("extraction_accuracy", "Extraction accuracy", "pct"),
    ("tool_recall", "Required tools called", "pct"),
    ("forbidden_tool_violations", "Forbidden tool calls", "int"),
    ("consistency", "Same answer on every repeat", "pct"),
    ("override_rate", "Runs the gate changed", "pct"),
    ("human_review_rate", "Runs sent to a person", "pct"),
    ("clean_clear_rate", "Clean invoices cleared", "pct"),
    ("avg_steps", "Average agent steps", "num"),
    ("step_budget_hits", "Step budget used up", "int"),
    ("p50_seconds", "Median seconds per invoice", "num"),
    ("p95_seconds", "95th percentile seconds", "num"),
    ("run_errors", "Run errors", "int"),
]


def load_results(folder: Path = RESULTS) -> list[dict]:
    """Every results file, newest run first. Unreadable files are skipped."""
    found = []
    for path in folder.glob("*.json"):
        try:
            data = json.loads(path.read_text("utf-8"))
            data["meta"]["label"]
        except (ValueError, KeyError, TypeError):
            continue
        data["file"] = path.name
        found.append(data)
    return sorted(found, key=lambda d: d["meta"].get("started", ""), reverse=True)


def title(result: dict) -> str:
    """A results file's name in the picker: label, split and date."""
    meta = result["meta"]
    partial = " (stopped early)" if result.get("partial") else ""
    return f"{meta['label']} · {meta['split']} split · {meta.get('date', '')}{partial}"


def show(value, kind: str) -> str:
    """A metric value as text: a percentage, a number, or a dash when missing."""
    if value is None:
        return "—"
    if kind == "pct":
        return f"{value:.0%}"
    if kind == "num":
        return f"{value:.1f}"
    return str(value)


def metric_rows(result: dict) -> list[dict]:
    """Table rows for the metrics of a results file, with whether each goal was met."""
    summary, goals = result["summary"], result.get("goals_met") or {}
    rows = []
    for key, label, kind in METRICS:
        if key not in summary:
            continue
        goal = goals.get(key)
        rows.append(
            {
                "Metric": label,
                "Value": show(summary[key], kind),
                "Goal": "" if goal is None else ("met" if goal else "missed"),
            }
        )
    return rows


def false_clears(result: dict) -> dict:
    """The headline: invoices that needed action but were cleared, by the agent alone and
    after the policy gate. Counted from the rows, so the numbers are exact. Scanned PDFs
    never reach the agent and are measured on their own (as in docs/evaluation.md)."""
    needing_action = [
        r for r in result["rows"] if r["expected"] != "clear" and r["status"] != "needs_ocr"
    ]
    return {
        "runs": len(needing_action),
        "raw": sum(r["raw"] == "clear" for r in needing_action),
        "final": sum(r["final"] == "clear" for r in needing_action),
    }


def confusion_rows(result: dict) -> list[dict]:
    """Table rows counting expected against final decisions."""
    rows = []
    for pair, count in (result["summary"].get("confusion") or {}).items():
        expected, final = pair.split("->")
        rows.append({"Expected": expected, "Final decision": final, "Runs": count})
    return rows
