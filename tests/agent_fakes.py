"""A scripted fake chat model and helpers for the agent graph tests.

The real tools run against a seeded database, so only the model is fake.
"""

import json
import sys
from functools import partial
from itertools import count
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from auditlens.agent.graph import make_graph
from auditlens.agent.policy import policy_gate
from auditlens.agent.state import build_preflight, initial_state
from auditlens.schemas import Recommendation
from auditlens.tools import RunContext, build_tools

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_agent_state import TEXT, make_invoice

CLEAR = Recommendation(
    decision="clear", confidence=0.9, reasons=["Maths correct."], evidence=["verify_calculations"]
)
_ids = count()
FILE_HASH = "0" * 64  # matches no file in the seed


def call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def asks(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


class FakeStructured:
    def __init__(self, owner):
        self.owner = owner

    def invoke(self, prompt):
        self.owner.final_prompts.append(list(prompt))
        answer = self.owner.finals.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def raw_answer(reply) -> dict:
    """What with_structured_output(..., include_raw=True) returns for a reply: the model's
    text as it would arrive (complete JSON, or empty for None)."""
    text = "" if reply is None else json.dumps(reply)
    return {"raw": AIMessage(content=text), "parsed": reply, "parsing_error": None}


class FakeChat:
    """Replies with the scripted messages in order, then stops calling tools."""

    def __init__(self, replies=(), finals=(CLEAR,)):
        self.replies = list(replies)
        self.finals = list(finals)
        self.prompts = []
        self.final_prompts = []

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    def with_structured_output(self, schema):
        assert schema is Recommendation
        return FakeStructured(self)

    def invoke(self, messages):
        self.prompts.append(list(messages))
        return self.replies.pop(0) if self.replies else AIMessage(content="Done.")


class DraftLLM:
    """Used inside draft_supplier_query to write the email body."""

    def invoke(self, prompt):
        return AIMessage(content="Could you please send your TRN?")


def tools_for(inv, conn):
    ctx = RunContext(invoice=inv, file_hash=FILE_HASH, ungrounded_amounts=[])
    return build_tools(ctx, conn, DraftLLM())


def gate_for(conn):
    return partial(policy_gate, conn_ro=conn, file_hash=FILE_HASH)


def start_state(inv):
    return initial_state(inv, build_preflight(inv, TEXT))


def run(fake: FakeChat, conn, max_steps: int | None = None, **invoice_changes):
    """Run the graph to the end. max_steps=None uses the default budget from settings."""
    inv = make_invoice(**invoice_changes)
    budget = {} if max_steps is None else {"max_steps": max_steps}
    graph = make_graph(fake, tools_for(inv, conn), gate_for(conn), **budget)
    return graph.invoke(start_state(inv))


def tool_messages(state) -> list[ToolMessage]:
    return [m for m in state["messages"] if isinstance(m, ToolMessage)]
