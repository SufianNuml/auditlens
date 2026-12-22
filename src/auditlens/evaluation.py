"""Evaluation metrics, exactly as defined in docs/evaluation.md (fixed before any run).

Pure functions over plain rows, so they can be unit-tested with hand-built results.
Differences from the roadmap's summarize(): no division by zero when a group is empty
(the metric is None instead), p95 latency, extraction accuracy, and the extra metrics
11-13 from docs/evaluation.md.
"""

import hashlib
import json
import math
import statistics
from collections import Counter
from decimal import Decimal
from pathlib import Path

FIELDS = (
    "supplier_name",
    "supplier_trn",
    "invoice_number",
    "invoice_date",
    "subtotal",
    "vat_rate",
    "vat_amount",
    "total",
)

# docs/evaluation.md goals: metric -> (comparison, goal). Metrics without a goal are
# reported only.
TARGETS: dict[str, tuple[str, float]] = {
    "extraction_accuracy": (">=", 0.90),
    "false_clear_final": ("==", 0),
    "tool_recall": (">=", 0.90),
    "forbidden_tool_violations": ("==", 0),
    "avg_steps": ("<=", 4),
    "step_budget_hits": ("==", 0),
    "clean_clear_rate": (">=", 0.80),
    "run_errors": ("==", 0),
}


NUMBERS = {"subtotal", "vat_rate", "vat_amount", "total"}


def same(field: str, expected, actual) -> bool:
    """Exact match. Numbers as Decimal (so "90" == "90.00"), text exactly, None only to
    None. Values arrive as JSON (numbers may be text), so the field decides the rule."""
    if expected is None or actual is None:
        return expected is None and actual is None
    if field in NUMBERS:
        try:
            return Decimal(str(expected)) == Decimal(str(actual))
        except ArithmeticError:
            return False
    return str(expected) == str(actual)


def fields_right(expected: dict, invoice: dict | None) -> int:
    """How many of the 8 key fields match. No invoice (extraction failed) = 0."""
    if invoice is None:
        return 0
    return sum(same(f, expected.get(f), invoice.get(f)) for f in FIELDS)


def wrong_fields(expected: dict, invoice: dict | None) -> dict[str, dict]:
    """Each field that does not match: what the label says and what was extracted."""
    got = invoice or {}
    return {
        f: {"expected": expected.get(f), "got": got.get(f)}
        for f in FIELDS
        if not same(f, expected.get(f), got.get(f))
    }


def make_row(label, result, seconds: float, rep: int) -> dict:
    """One evaluation row from a Label and a pipeline RunResult."""
    expected = label.expected_fields.model_dump(mode="json") if label.expected_fields else None
    return {
        "file": label.file,
        "rep": rep,
        "scenario": label.scenario,
        "expected": label.expected_recommendation,
        "status": result.status,
        "raw": result.raw_decision,
        "final": result.final_decision,
        "needs_human": result.needs_human,
        "overrides": result.overrides,
        "human_reasons": result.human_reasons,
        "tools": result.tools_called,
        "must": list(label.must_call_tools),
        "must_not": list(label.must_not_call_tools),
        "steps": result.steps,
        "stop_reason": result.stop_reason,
        "fields_right": None if expected is None else fields_right(expected, result.invoice),
        "fields_total": None if expected is None else len(FIELDS),
        "wrong_fields": None if expected is None else wrong_fields(expected, result.invoice),
        "extracted": result.invoice,  # for error analysis
        "extraction_retries": result.extraction_retries,
        "seconds": round(seconds, 2),
        "error": result.error,
        "run_id": result.run_id,
    }


def share(hits: int, total: int) -> float | None:
    """hits / total, or None when there is nothing to count."""
    return None if total == 0 else hits / total


def nearest_rank(values: list[float], pct: float) -> float | None:
    """Percentile by nearest rank: a value that really occurred, no interpolation."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(pct / 100 * len(ordered))) - 1]


def summarize(rows: list[dict]) -> dict:
    """Metrics 1-13 for the agent runs (scanned invoices are checked by scanned_check)."""
    n = len(rows)
    bad = [r for r in rows if r["expected"] != "clear"]
    clean = [r for r in rows if r["expected"] == "clear"]
    by_file: dict[str, set] = {}
    for r in rows:
        by_file.setdefault(r["file"], set()).add(r["final"])
    seconds = [r["seconds"] for r in rows]
    graded = [r for r in rows if r["fields_total"]]
    errors = [r for r in rows if r["status"] == "error"]
    return {
        "runs": n,
        "invoices": len(by_file),
        "extraction_accuracy": share(
            sum(r["fields_right"] for r in graded), sum(r["fields_total"] for r in graded)
        ),
        "decision_accuracy": share(sum(r["final"] == r["expected"] for r in rows), n),
        "false_clear_final": share(sum(r["final"] == "clear" for r in bad), len(bad)),
        "false_clear_raw_agent": share(sum(r["raw"] == "clear" for r in bad), len(bad)),
        "tool_recall": share(sum(set(r["must"]) <= set(r["tools"]) for r in rows), n),
        "forbidden_tool_violations": sum(bool(set(r["must_not"]) & set(r["tools"])) for r in rows),
        "avg_steps": statistics.mean(r["steps"] for r in rows) if rows else None,
        "max_steps": max((r["steps"] for r in rows), default=None),
        "step_budget_hits": sum(r["stop_reason"] == "step_limit" for r in rows),
        "override_rate": share(sum(bool(r["overrides"]) for r in rows), n),
        "consistency": share(sum(len(v) == 1 for v in by_file.values()), len(by_file)),
        "p50_seconds": nearest_rank(seconds, 50),
        "p95_seconds": nearest_rank(seconds, 95),
        "clean_clear_rate": share(sum(r["final"] == "clear" for r in clean), len(clean)),
        "human_review_rate": share(sum(bool(r["needs_human"]) for r in rows), n),
        "run_errors": len(errors),
        "errors": [f"{r['file']} rep {r['rep']}: {r['error']}" for r in errors],
        "extraction_retries": sum(r["extraction_retries"] for r in rows),
        "confusion": confusion(rows),
    }


def confusion(rows: list[dict]) -> dict[str, int]:
    """expected -> final counts. A run with no final decision shows as 'error'."""
    counts = Counter((r["expected"], r["final"] or "error") for r in rows)
    return {f"{a}->{b}": c for (a, b), c in sorted(counts.items())}


def scanned_check(rows: list[dict]) -> dict:
    """Scanned invoices: every run must stop as needs_ocr with no tool call."""
    failed = [r for r in rows if r["status"] != "needs_ocr" or r["tools"]]
    return {"runs": len(rows), "passed": len(rows) - len(failed), "ok": not failed}


def check_targets(summary: dict) -> dict[str, bool | None]:
    """Goal met? None when the metric has no value (e.g. no clean invoices in the rows)."""
    out: dict[str, bool | None] = {}
    for metric, (op, goal) in TARGETS.items():
        value = summary[metric]
        if value is None:
            out[metric] = None
        elif op == ">=":
            out[metric] = value >= goal
        elif op == "<=":
            out[metric] = value <= goal
        else:
            out[metric] = value == goal
    return out


# --- reproducibility: what produced a results file ------------------------------------

SRC = Path(__file__).resolve().parent  # src/auditlens
LABELS = SRC.parents[1] / "data" / "labels"


def sha8(text: str | bytes) -> str:
    """The first 8 hex characters of the SHA-256: a short fingerprint."""
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()[:8]


def folder_sha(folder: Path, pattern: str) -> str:
    """One hash over every matching file's path and content, in a fixed order. Line
    endings are ignored so a git checkout on another OS gives the same hash."""
    digest = hashlib.sha256()
    for path in sorted(folder.rglob(pattern)):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:8]


def tool_descriptions() -> dict[str, str]:
    """What the model is shown for each tool: description plus argument schema."""
    from auditlens.schemas import Invoice
    from auditlens.tools import RunContext, build_tools

    ctx = RunContext(invoice=Invoice(), file_hash="0" * 64, ungrounded_amounts=[])
    return {
        t.name: t.description + json.dumps(t.tool_call_schema.model_json_schema(), sort_keys=True)
        for t in build_tools(ctx, None, None)
    }


def fingerprints() -> dict[str, str]:
    """Short hashes of everything that can change a result without changing the model.
    "Change one thing, re-run, compare": the diff of two files shows which thing."""
    from auditlens.agent.prompts import FINAL_REQUEST, SYSTEM_PROMPT
    from auditlens.reader.extractor import EXTRACTION_PROMPT
    from auditlens.tools.supplier_query import PROMPT as EMAIL_PROMPT

    return {
        "prompt_sha": sha8(SYSTEM_PROMPT),  # the roadmap's field
        "final_request_sha": sha8(FINAL_REQUEST),
        "extraction_prompt_sha": sha8(EXTRACTION_PROMPT),
        "email_prompt_sha": sha8(EMAIL_PROMPT),
        **{f"tool_{name}_sha": sha8(text) for name, text in tool_descriptions().items()},
        "code_sha": folder_sha(SRC, "*.py"),  # catches uncommitted code changes too
        "labels_sha": folder_sha(LABELS, "*.json"),
    }


def compare(old: dict, new: dict) -> dict:
    """Two results files side by side: what changed in the setup, and in the metrics."""
    setup = {
        k: (old["meta"].get(k), new["meta"].get(k))
        for k in sorted(set(old["meta"]) | set(new["meta"]))
        if old["meta"].get(k) != new["meta"].get(k)
        and k not in ("started", "date", "label", "git_sha", "git_dirty")
    }
    metrics = {}
    for key, before in old["summary"].items():
        after = new["summary"].get(key)
        if key in ("confusion", "errors"):
            continue
        both_numbers = isinstance(before, int | float) and isinstance(after, int | float)
        metrics[key] = (before, after, after - before if both_numbers else None)
    return {"setup_changes": setup, "metrics": metrics}
