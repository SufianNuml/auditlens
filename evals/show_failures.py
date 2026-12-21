"""Print every run in a results file that went wrong in any way, with its full trace,
for the error analysis (docs/error_analysis.md).

Run:  python evals/show_failures.py evals/results/<file>.json [--all]

A run is shown when its final decision is wrong, a must-call tool was missed, a
forbidden tool was called, it ended in an error, or an extracted field was wrong.
--all shows every run.
"""

import json
import sys
from pathlib import Path

from auditlens.agent.trace import describe


def problems(row: dict) -> list[str]:
    found = []
    if row["final"] != row["expected"]:
        found.append(f"decision: expected {row['expected']}, final {row['final']}")
    if row["raw"] == "clear" and row["expected"] != "clear":
        found.append("raw agent cleared a bad invoice")
    if missed := [t for t in row["must"] if t not in row["tools"]]:
        found.append(f"must-call missed: {missed}")
    if called := [t for t in row["must_not"] if t in row["tools"]]:
        found.append(f"forbidden tool called: {called}")
    if row["status"] == "error":
        found.append(f"run error: {row['error']}")
    for field, values in (row.get("wrong_fields") or {}).items():
        found.append(f"field {field}: expected {values['expected']}, got {values['got']}")
    return found


def show(row: dict, found: list[str]) -> None:
    print(f"\n=== {row['file']} rep {row['rep']} ({row['scenario']}, {row['seconds']:.0f}s)")
    for line in found or ["no problems"]:
        print(f"  ! {line}")
    print(f"  raw {row['raw']} -> final {row['final']} | needs human {row['needs_human']}")
    print(f"  tools {row['tools']} | steps {row['steps']} | stop {row['stop_reason']}")
    for o in row["overrides"]:
        print(f"  override: {o['from_decision']} -> {o['to_decision']}: {o['reason']}")
    for r in row["human_reasons"]:
        print(f"  human: {r}")
    for entry in row.get("trace") or []:
        print(f"    {describe(entry)}")


def main(path: str, show_all: bool) -> None:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    shown = 0
    for row in report["rows"]:
        if row["scenario"] == "scanned":
            continue
        found = problems(row)
        if found or show_all:
            show(row, found)
            shown += 1
    print(f"\n{shown} of {len(report['rows'])} runs shown")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--all"]
    if len(args) != 1:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(args[0], "--all" in sys.argv)
