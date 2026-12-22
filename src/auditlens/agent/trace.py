"""Turn the graph's stream into a trace: one plain-JSON entry per thing that happened.

The trace is the audit trail (what the agent asked for, what each tool answered, why it
stopped, what it recommended) and the debugging tool. It is saved in agent_runs.trace_json.

Every entry has: seq, at (UTC time), elapsed_s, node, event. Then, by event:
  tool_call        tool, args               the model asked for a tool
  stop             reason, text             the model's turn ended the loop
  step_limit                                the step budget was used up
  tool_result      tool, ok, summary, error what the tool answered
  recommendation   decision, confidence, reasons, evidence
  no_recommendation  error
  policy_gate      final_decision, overrides, needs_human, human_reasons,
                   unsupported_evidence
  review           reviewer, decision, reason   a person decided (Phase 9)
  review_recorded                           the decision is in review_log
  stored                                    the invoice and the run are saved
"""

import json
from datetime import UTC, datetime

from langchain_core.messages import BaseMessage

GATE_KEYS = ("final_decision", "overrides", "needs_human", "human_reasons", "unsupported_evidence")
MAX_TEXT = 500  # model text and arguments can be long; the trace keeps the start


def _clip(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3] + "..."


def _args(args: dict) -> dict | str:
    """Arguments as the model sent them (including invented ones), clipped if huge."""
    dumped = json.dumps(args, sort_keys=True, default=str)
    return args if len(dumped) <= MAX_TEXT else _clip(dumped)


def _tool_result(message: BaseMessage) -> dict:
    content = str(message.content)
    if getattr(message, "status", None) == "error":
        return {"tool": message.name, "ok": False, "summary": None, "error": _clip(content)}
    try:
        result = json.loads(content)
        ok = result["ok"] is True
        return {
            "tool": message.name,
            "ok": ok,
            "summary": result.get("summary"),
            "error": None if ok else result.get("error"),
        }
    except (ValueError, KeyError, TypeError):
        return {"tool": message.name, "ok": False, "summary": None, "error": _clip(content)}


def events_for(node: str, update: dict) -> list[dict]:
    """The trace events of one node's state update (without seq and time)."""
    if node == "agent":
        if update.get("step_limit_hit"):
            return [{"event": "step_limit"}]
        reply = update["messages"][0]
        # A reply that also stops the loop (loop protection) goes to finalize: its calls
        # are never run, and the trace must not suggest they were.
        stopped = bool(update.get("stop_reason"))
        events = [
            {
                "event": "tool_call",
                "tool": c["name"],
                "args": _args(c["args"]),
                **({"not_run": True} if stopped else {}),
            }
            for c in reply.tool_calls
        ]
        if update.get("stop_reason"):
            events.append(
                {"event": "stop", "reason": update["stop_reason"], "text": _clip(reply.content)}
            )
        return events
    if node == "tools":
        return [{"event": "tool_result", **_tool_result(m)} for m in update["messages"]]
    if node == "finalize":
        rec = update.get("recommendation")
        if rec is None:
            return [{"event": "no_recommendation", "error": update.get("finalize_error")}]
        return [{"event": "recommendation", **rec}]
    if node == "policy_gate":
        return [
            {
                "event": "policy_gate",
                **{k: update.get(k) for k in GATE_KEYS},
            }
        ]
    if node == "human_review":
        return [{"event": "review", **update["review"]}]
    if node == "record_review":
        return [{"event": "review_recorded"}]
    if node == "persist":
        return [{"event": "stored"}]
    return [{"event": "update", "keys": sorted(update)}]  # a node added in a later phase


class Trace:
    """Collects events as the graph streams, numbering and timestamping them."""

    def __init__(self, entries: list[dict] | None = None):
        """entries: the trace so far, when a paused run is resumed. New entries carry on
        its numbering; their elapsed_s counts from the start of this call."""
        self.entries: list[dict] = list(entries or [])
        self.started = datetime.now(UTC)

    def add(self, node: str, update: dict) -> list[dict]:
        """Add the trace entries for one node's update, and return them."""
        moment = datetime.now(UTC)
        added = []
        for event in events_for(node, update or {}):
            entry = {
                "seq": len(self.entries) + 1,
                "at": moment.isoformat(timespec="milliseconds"),
                "elapsed_s": round((moment - self.started).total_seconds(), 2),
                "node": node,
                **event,
            }
            self.entries.append(entry)
            added.append(entry)
        return added


def describe(entry: dict) -> str:
    """One readable line per entry, for scripts and logs."""
    head = f"[{entry['elapsed_s']:6.1f}s] {entry['node']:8}"
    match entry["event"]:
        case "tool_call":
            args = "" if entry["args"] == {} else f" {json.dumps(entry['args'], default=str)}"
            return f"{head} -> {entry['tool']}{args}"
        case "tool_result":
            outcome = entry["summary"] if entry["ok"] else f"FAILED: {entry['error']}"
            return f"{head}    {entry['tool']}: {outcome}"
        case "stop":
            return f"{head} stops: {entry['reason']}"
        case "step_limit":
            return f"{head} step budget used up"
        case "recommendation":
            reasons = "".join(f"\n{' ' * 20}- {r}" for r in entry["reasons"])
            return (
                f"{head} RECOMMENDATION {entry['decision']} "
                f"(confidence {entry['confidence']}){reasons}"
                f"\n{' ' * 20}evidence: {entry['evidence']}"
            )
        case "no_recommendation":
            return f"{head} NO RECOMMENDATION: {entry['error']}"
        case "review":
            why = f": {entry['reason']}" if entry["reason"] else ""
            return f"{head} REVIEW by {entry['reviewer']}: {entry['decision']}{why}"
        case "review_recorded":
            return f"{head} review saved"
        case "stored":
            return f"{head} run closed, result stored"
        case "policy_gate":
            pad = " " * 20
            who = "needs a person" if entry["needs_human"] else "no person needed"
            lines = [f"{head} FINAL {entry['final_decision']} ({who})"]
            lines += [
                f"{pad}override: {o['from_decision']} -> {o['to_decision']}: {o['reason']}"
                for o in entry["overrides"]
            ]
            lines += [f"{pad}human: {r}" for r in entry["human_reasons"]]
            if entry["unsupported_evidence"]:
                lines.append(f"{pad}evidence not from a tool: {entry['unsupported_evidence']}")
            return "\n".join(lines)
        case _:
            return f"{head} {entry['event']}"
