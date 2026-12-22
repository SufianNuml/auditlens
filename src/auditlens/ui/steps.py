"""Plain-English lines for what the agent is doing, shown live on the Investigate page."""

STAGES = {
    "reading": "Reading the PDF text...",
    "extracting": "The model is reading the invoice fields (about 30 seconds)...",
    "investigating": "The agent is investigating...",
}

TOOL_NAMES = {
    "verify_calculations": "checking the arithmetic",
    "search_duplicates": "searching for duplicates",
    "get_supplier_history": "looking up the supplier's history",
    "draft_supplier_query": "drafting an email to the supplier",
}

DECISIONS = {"clear": "clear", "flag": "flag", "request_info": "request more information"}


def tool_label(tool: str) -> str:
    """A tool's name as the user sees it."""
    return TOOL_NAMES.get(tool, tool)


def step_text(entry: dict) -> str | None:
    """One markdown line for a trace entry, or None for entries not worth a line."""
    match entry["event"]:
        case "tool_call" if entry.get("not_run"):
            return f"🔁 Asked for **{entry['tool']}** again: not run (loop protection)"
        case "tool_call":
            return f"🔧 Calling **{entry['tool']}**: {tool_label(entry['tool'])}"
        case "tool_result":
            mark = "✅" if entry["ok"] else "⚠️"
            what = entry["summary"] if entry["ok"] else f"failed: {entry['error']}"
            return f"{mark} {entry['tool']}: {what}"
        case "stop" if entry.get("reason") == "repeated_call":
            return "🔁 The agent repeated a tool call: loop protection stopped it"
        case "stop":
            return "🧠 The agent has finished its checks"
        case "step_limit":
            return "⏱️ Step budget used up: the agent was stopped"
        case "recommendation":
            return (
                f"💬 Agent recommends **{DECISIONS[entry['decision']]}** "
                f"(confidence {entry['confidence']:.0%})"
            )
        case "no_recommendation":
            return "⚠️ The agent gave no valid recommendation"
        case "policy_gate":
            final = DECISIONS[entry["final_decision"]]
            line = f"🛡️ Policy gate: final decision **{final}**"
            if entry["overrides"]:
                line += " (changed the agent's decision)"
            if entry["needs_human"]:
                line += ", a person must review it"
            return line
        case "review":
            return f"👤 {entry['reviewer']} decided: {entry['decision']}"
        case "stored":
            return "💾 Result stored"
        case "same_file":
            return f"📄 Same file as run {entry['original_run']}: not investigated again"
    return None
