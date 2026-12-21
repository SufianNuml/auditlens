"""Compare two evaluation results files: what changed in the setup, and in the metrics.

Run:  python evals/compare.py evals/results/2026-12-21_baseline.json evals/results/<new>.json
"""

import json
import sys
from pathlib import Path

from auditlens.evaluation import compare


def fmt(value) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def main(old_path: str, new_path: str) -> None:
    old, new = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (old_path, new_path))
    for name, report in (("old", old), ("new", new)):
        if report.get("partial", False):
            sys.exit(f"the {name} file is from a run that did not finish")
    diff = compare(old, new)
    print(f"old: {old['meta'].get('label')} ({old['meta'].get('started')})")
    print(f"new: {new['meta'].get('label')} ({new['meta'].get('started')})\n")
    print("setup changes:" if diff["setup_changes"] else "setup changes: none")
    for key, (before, after) in diff["setup_changes"].items():
        print(f"  {key}: {before} -> {after}")
    print(f"\n{'metric':26} {'old':>8} {'new':>8} {'change':>8}")
    for key, (before, after, change) in diff["metrics"].items():
        delta = "" if change is None else f"{change:+.2f}"
        print(f"  {key:24} {fmt(before):>8} {fmt(after):>8} {delta:>8}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1], sys.argv[2])
