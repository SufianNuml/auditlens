"""Run the LangGraph agent on dev invoices and print what it did, step by step.

Run:  python scripts/run_agent.py                      pass B (all 4 tools) on the three
                                                       scenarios: inv_01 clean, inv_08
                                                       missing TRN, inv_12 new supplier
                                                       with a calculation error
      python scripts/run_agent.py --pass a inv_01      pass A: only verify_calculations
                                                       and search_duplicates
      python scripts/run_agent.py --fresh inv_03       re-extract instead of the cache

Each invoice becomes a row in agent_runs with its full trace (trace_json). The run stays
'investigating' until the policy gate and human review exist (Phases 7 and 9).

Needs Ollama and a seeded database (python scripts/seed_db.py). Dev split only.
Extractions are cached in .cache/extractions (keyed by file hash and model): extraction
was already measured in Phase 3, and it takes ~30 s per invoice.
"""

import argparse
import sys
from functools import partial
from pathlib import Path

import httpx

from auditlens.agent.graph import make_graph
from auditlens.agent.policy import policy_gate
from auditlens.agent.run import investigate
from auditlens.agent.state import build_preflight, initial_state
from auditlens.agent.trace import describe
from auditlens.config import settings
from auditlens.db.repo import connect, create_run, load_run, update_run
from auditlens.labels import load_labels
from auditlens.llm import make_chat
from auditlens.reader.extractor import extract_invoice
from auditlens.reader.pdf import extract_text, is_probably_scanned, sha256_file
from auditlens.schemas import Invoice
from auditlens.tools import RunContext, build_tools

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / ".cache" / "extractions"
DEFAULT_IDS = ["inv_01", "inv_08", "inv_12"]
PASS_A = {"verify_calculations", "search_duplicates"}


def extracted(text: str, file_hash: str, llm, fresh: bool) -> Invoice:
    cached = CACHE / f"{file_hash[:16]}_{settings.ollama_model.replace(':', '_')}.json"
    if cached.exists() and not fresh:
        return Invoice.model_validate_json(cached.read_text(encoding="utf-8"))
    inv = extract_invoice(text, llm)
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(inv.model_dump_json(indent=2), encoding="utf-8")
    return inv


def run_one(label, llm, ro_conn, rw_conn, pass_name: str, fresh: bool) -> list[str]:
    """Investigate one invoice as a saved run. Returns the tools that ran."""
    path = DATA / "invoices" / label.file
    file_hash = sha256_file(str(path))
    run_id = create_run(rw_conn, label.file, file_hash)
    text = extract_text(str(path))
    if is_probably_scanned(text):
        update_run(rw_conn, run_id, status="needs_ocr")
        print(f"  run {run_id}: scanned PDF, the agent never runs on it")
        return []
    inv = extracted(text, file_hash, llm, fresh)
    update_run(rw_conn, run_id, extracted_json=inv.model_dump(mode="json"))
    preflight = build_preflight(inv, text)
    print(
        f"  run {run_id}\n  pre-flight: missing={preflight.missing_fields or 'none'}, "
        f"supplier must provide={preflight.supplier_must_provide or 'none'}"
    )

    ctx = RunContext(
        invoice=inv, file_hash=file_hash, ungrounded_amounts=preflight.ungrounded_amounts
    )
    tools = build_tools(ctx, ro_conn, llm)
    if pass_name == "a":
        tools = [t for t in tools if t.name in PASS_A]
    gate = partial(policy_gate, conn_ro=ro_conn, file_hash=file_hash)
    graph = make_graph(llm, tools, gate)
    state = initial_state(inv, preflight)
    investigate(graph, state, rw_conn, run_id, settings.ollama_model, on_entry=show)

    saved = load_run(rw_conn, run_id)
    print(
        f"  saved: {len(saved['trace_json'])} trace entries, steps={saved['steps']}, "
        f"raw={saved['raw_decision']}, final={saved['final_decision']}, draft email={'yes' if saved['draft_email'] else 'no'}"
    )
    return [e["tool"] for e in saved["trace_json"] if e["event"] == "tool_result"]


def show(entry: dict) -> None:
    print("  " + describe(entry).replace("\n", "\n  "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", default=DEFAULT_IDS)
    parser.add_argument("--pass", dest="pass_name", choices=["a", "b"], default="b")
    parser.add_argument("--fresh", action="store_true", help="re-extract, ignore the cache")
    args = parser.parse_args()

    labels = {lb.file[:6]: lb for lb in load_labels(DATA / "labels") if lb.split == "dev"}
    unknown = set(args.ids) - set(labels)
    if unknown:
        sys.exit(f"not dev invoices: {', '.join(sorted(unknown))}")

    llm = make_chat()
    db = str(ROOT / settings.db_path)
    ro_conn = connect(db, read_only=True)  # the tools only ever get this one
    rw_conn = connect(db)  # for saving the run
    print(
        f"model: {settings.ollama_model} | pass {args.pass_name.upper()} | "
        f"step budget {settings.max_agent_steps}"
    )
    try:
        for inv_id in args.ids:
            label = labels[inv_id]
            print(f"\n=== {label.file} | expected: {label.expected_recommendation} ===")
            called = run_one(label, llm, ro_conn, rw_conn, args.pass_name, args.fresh)
            missed = [t for t in label.must_call_tools if t not in called]
            wrong = [t for t in label.must_not_call_tools if t in called]
            if args.pass_name == "b":
                print(f"  sequence: {' -> '.join(called) or 'no tools'}")
                print(
                    f"  must-call missed: {missed or 'none'} | must-not called: {wrong or 'none'}"
                )
    except (ConnectionError, httpx.TransportError) as exc:
        sys.exit(f"Cannot reach Ollama at {settings.ollama_base_url}: {exc}")
    finally:
        ro_conn.close()
        rw_conn.close()


if __name__ == "__main__":
    # model text can hold any character (e.g. "\u2260"); a Windows console would crash
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
