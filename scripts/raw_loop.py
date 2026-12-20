"""Phase 6, step 1: the agent loop written by hand, with no framework.

This shows the whole mechanism LangGraph will later wrap:
  1. the model gets the tool schemas and the task
  2. it answers with tool calls instead of text
  3. we run each tool and append the result as a ToolMessage
  4. repeat until the model stops calling tools (or the step budget runs out)

Run:  python scripts/raw_loop.py                   inv_01 (clean), inv_08 (missing TRN),
                                                   inv_05 (calculation error)
      python scripts/raw_loop.py inv_03 inv_12     other dev invoices

Needs Ollama and a seeded database (python scripts/seed_db.py). Dev split only.
"""

import json
import sys
import time
from pathlib import Path

import httpx
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from auditlens.agent.prompts import SYSTEM_PROMPT, build_task
from auditlens.agent.state import build_preflight
from auditlens.config import settings
from auditlens.db.repo import connect
from auditlens.labels import load_labels
from auditlens.llm import make_chat
from auditlens.reader.extractor import extract_invoice
from auditlens.reader.pdf import extract_text, is_probably_scanned, sha256_file
from auditlens.tools import RunContext, build_tools

DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_IDS = ["inv_01", "inv_08", "inv_05"]


def short(text: str, n: int = 160) -> str:
    """The tool's one-line summary, for printing."""
    try:
        return json.loads(text)["summary"][:n]
    except (ValueError, KeyError, TypeError):
        return text[:n]


def run_loop(llm, tools, task: str, max_steps: int) -> list[str]:
    llm_with_tools = llm.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=task)]
    called = []

    for step in range(1, max_steps + 1):
        ai = llm_with_tools.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            print(f"  step {step}: no tool call -> stop")
            print("  final answer:", " ".join(ai.content.split())[:400])
            return called
        for call in ai.tool_calls:
            name, args = call["name"], call["args"]
            called.append(name)
            if name in tools_by_name:
                result = tools_by_name[name].invoke(args)
            else:  # the model invented a tool: tell it, do not crash
                result = json.dumps({"ok": False, "summary": f"Unknown tool {name}."})
            print(f"  step {step}: {name}({json.dumps(args)}) -> {short(str(result))}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    print(f"  step budget of {max_steps} reached -> forced stop")
    return called


def main(ids: list[str]) -> None:
    labels = {lb.file[:6]: lb for lb in load_labels(DATA / "labels") if lb.split == "dev"}
    unknown = set(ids) - set(labels)
    if unknown:
        sys.exit(f"not dev invoices: {', '.join(sorted(unknown))}")

    llm = make_chat()
    conn = connect(settings.db_path, read_only=True)
    print(f"model: {settings.ollama_model}")
    try:
        for inv_id in ids:
            label = labels[inv_id]
            path = DATA / "invoices" / label.file
            print(f"\n=== {label.file} (expected: {label.expected_recommendation}) ===")
            text = extract_text(str(path))
            if is_probably_scanned(text):
                print("  scanned PDF: the agent never runs on it")
                continue
            start = time.perf_counter()
            inv = extract_invoice(text, llm)
            preflight = build_preflight(inv, text)
            ctx = RunContext(
                invoice=inv,
                file_hash=sha256_file(str(path)),
                ungrounded_amounts=preflight.ungrounded_amounts,
            )
            task = build_task(inv.model_dump(mode="json"), preflight.model_dump())
            called = run_loop(llm, build_tools(ctx, conn, llm), task, settings.max_agent_steps)
            print(f"  tools called: {called or 'none'}")
            print(f"  should call: {label.must_call_tools} | must not: {label.must_not_call_tools}")
            print(f"  time: {time.perf_counter() - start:.0f}s")
    except (ConnectionError, httpx.TransportError) as exc:
        sys.exit(f"Cannot reach Ollama at {settings.ollama_base_url}: {exc}")
    finally:
        conn.close()


if __name__ == "__main__":
    # model text can hold any character (e.g. "\u2260"); a Windows console would crash
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1:] or DEFAULT_IDS)
