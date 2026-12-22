"""The investigation graph: agent -> tools -> agent ... -> finalize -> policy_gate.

agent     the model reads the conversation and either calls tools or stops
tools     runs the tools it chose; records the calls and any failed results
finalize  asks the model for a structured Recommendation
policy_gate  plain code recomputes the facts; can only make the decision stricter

Given a RunStore, the graph goes on to the human review and stores the result (see
agent/review.py): policy_gate -> (human_review -> record_review) -> persist -> END.
Without one (the evaluation, most tests) it ends after the gate and writes nothing.

The loop ends when the model stops calling tools, when the step budget runs out, or when
it repeats a call it already made. The reason is saved in state["stop_reason"].
"""

import json
from collections.abc import Callable, Sequence

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from auditlens.agent.policy import GateResult, gate_failed
from auditlens.agent.prompts import FINAL_REQUEST, SYSTEM_PROMPT
from auditlens.agent.review import (
    RunStore,
    human_review,
    make_persist,
    make_record_review,
    route_after_gate,
)
from auditlens.agent.state import AgentState
from auditlens.config import settings
from auditlens.schemas import Recommendation

MAX_ERROR = 300


def tool_error(message: ToolMessage) -> dict | None:
    """A failed tool result as {"tool", "error"}, or None if the tool worked.

    Two kinds of failure: ToolNode could not run the call at all (unknown tool, bad
    arguments: status "error"), or our tool ran and reported ok=false.
    """
    content = str(message.content)
    if message.status == "error":
        return {"tool": message.name, "error": content[:MAX_ERROR]}
    try:
        result = json.loads(content)
    except ValueError:
        return {"tool": message.name, "error": "the tool returned unreadable output"}
    if not isinstance(result, dict) or result.get("ok") is not True:
        error = result.get("error") if isinstance(result, dict) else None
        return {"tool": message.name, "error": str(error or "the tool reported a failure")}
    return None


def answered_only(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Drop the tool calls of a last message that were never run (the loop stopped).

    Chat APIs expect every tool call to be followed by its result.
    """
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return messages[:-1] + ([AIMessage(content=last.content)] if last.content else [])
    return messages


def graph_step_limit(max_steps: int, with_review: bool = False) -> int:
    """LangGraph's own cap on node runs in one call, sized so that our step budget always
    ends the loop first: the agent runs at most max_steps + 1 times (the last only notices
    the budget is spent), the tools max_steps times, finalize and the gate once each. One
    spare step. Any extra node run would mean a bug, and LangGraph then raises
    GraphRecursionError.

    with_review: the first call also runs human_review (where it pauses) or persist. The
    resume call only runs the last three nodes, far below the cap."""
    return 2 * max_steps + 4 + int(with_review)


def make_graph(
    llm,
    tools: Sequence[BaseTool],
    gate: Callable[[AgentState], GateResult],
    max_steps: int = settings.max_agent_steps,
    checkpointer: BaseCheckpointSaver | None = None,
    store: RunStore | None = None,
):
    """gate is required: no graph runs without the policy gate. Build it with
    functools.partial(policy_gate, conn_ro=..., file_hash=...).

    checkpointer saves the state after every node (see agent/checkpoint.py). With one,
    every call needs thread_config(run_id); without one, the graph keeps nothing.

    store turns on the human review and the storing of the result. It needs a
    checkpointer: a paused run lives in the checkpoints until a reviewer resumes it."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if store is not None and checkpointer is None:
        raise ValueError("the human review needs a checkpointer to pause and resume")
    llm_with_tools = llm.bind_tools(tools)
    structured = llm.with_structured_output(Recommendation)
    tool_node = ToolNode(tools, handle_tool_errors=True)
    real_args = {t.name: set(t.args) for t in tools}

    def signature(call: dict) -> list[str]:
        """[name, args] for loop protection. The model sometimes invents arguments for
        tools that take none; those are ignored by the tool, so they are ignored here too.
        Otherwise the same call with different made-up arguments would not count as a
        repeat. List arguments are compared in sorted order."""
        known = real_args.get(call["name"], set())
        # a list argument is a set of choices (the issue codes): the same issues in
        # another order are the same call (docs/failure_scenarios.md, scenario 5)
        args = {
            k: sorted(v, key=str) if isinstance(v, list) else v
            for k, v in call["args"].items()
            if k in known
        }
        return [call["name"], json.dumps(args, sort_keys=True, default=str)]

    def agent_node(state: AgentState) -> dict:
        if state["steps"] >= max_steps:
            return {"step_limit_hit": True, "stop_reason": "step_limit"}
        reply = llm_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        update = {"messages": [reply], "steps": state["steps"] + 1}
        if not reply.tool_calls:
            update["stop_reason"] = "no_more_tools"
        elif any(signature(c) in state["tool_calls_made"] for c in reply.tool_calls):
            update["stop_reason"] = "repeated_call"
        return update

    def route_after_agent(state: AgentState) -> str:
        return "finalize" if state["stop_reason"] else "tools"

    def tools_node(state: AgentState) -> dict:
        calls = state["messages"][-1].tool_calls
        result = tool_node.invoke({"messages": state["messages"]})
        errors = [e for m in result["messages"] if (e := tool_error(m))]
        return {
            "messages": result["messages"],
            "tool_calls_made": state["tool_calls_made"] + [signature(c) for c in calls],
            "tool_errors": state["tool_errors"] + errors,
        }

    def finalize_node(state: AgentState) -> dict:
        prompt = [
            SystemMessage(content=SYSTEM_PROMPT),
            *answered_only(state["messages"]),
            HumanMessage(content=FINAL_REQUEST),
        ]
        error = ""
        for _ in range(2):  # one retry, telling the model what was wrong
            try:
                rec = structured.invoke(prompt)
                if rec is None:
                    raise ValueError("no recommendation was returned")
                rec = Recommendation.model_validate(rec, from_attributes=True)
                return {"recommendation": rec.model_dump()}
            except (ValidationError, OutputParserException, ValueError) as exc:
                error = " ".join(str(exc).split())[:MAX_ERROR]
                prompt.append(HumanMessage(content=f"That answer was invalid: {error}. Try again."))
        # no made-up decision: the policy gate sends a run without one to a human
        return {"recommendation": None, "finalize_error": error}

    def gate_node(state: AgentState) -> dict:
        try:
            result = gate(state)
        except Exception as exc:  # noqa: BLE001 - fail closed: flag and ask a person
            result = gate_failed(state, exc)
        return result.model_dump(mode="json")

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("finalize", finalize_node)
    builder.add_node("policy_gate", gate_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "finalize": "finalize"}
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("finalize", "policy_gate")
    if store is None:
        builder.add_edge("policy_gate", END)
    else:
        builder.add_node("human_review", human_review)
        builder.add_node("record_review", make_record_review(store))
        builder.add_node("persist", make_persist(store))
        builder.add_conditional_edges(
            "policy_gate", route_after_gate, {"human_review": "human_review", "persist": "persist"}
        )
        builder.add_edge("human_review", "record_review")
        builder.add_edge("record_review", "persist")
        builder.add_edge("persist", END)
    # Set explicitly: LangGraph's default cap has changed between versions (25 in older
    # releases, which a budget of 12 or more would hit) and can be set by an env variable.
    return builder.compile(checkpointer=checkpointer).with_config(
        recursion_limit=graph_step_limit(max_steps, with_review=store is not None)
    )
