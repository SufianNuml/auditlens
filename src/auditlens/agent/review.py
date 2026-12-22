"""The end of an investigation: a person reviews if needed, then the result is stored.

    policy_gate -> (needs a human?) -> human_review -> record_review -> persist -> END
                                  \\-> persist -> END

human_review   pauses the graph with interrupt() and waits for a reviewer's decision.
               When resumed, LangGraph runs this node again from its first line, so it
               must not write anything: it only reads the state and asks.
record_review  appends the decision to review_log (append-only).
persist        stores the invoice and closes the run, in one transaction.

These nodes write to the database, so they get the read-write connection; the tools and
the gate never do. The run id comes from the checkpoint thread id (agent/checkpoint.py).
"""

import sqlite3
from dataclasses import dataclass
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from auditlens.agent.state import AgentState
from auditlens.db.repo import (
    append_review,
    find_stored_invoice,
    has_review,
    insert_invoice,
    load_run,
    transaction,
    update_run,
)
from auditlens.schemas import Invoice
from auditlens.tools.duplicates import find_duplicates

ReviewChoice = Literal["approve_recommendation", "override_clear", "override_flag", "request_info"]
REVIEW_CHOICES: tuple[str, ...] = ReviewChoice.__args__

# what the invoice becomes after each kind of review
OUTCOME = {"override_clear": "clear", "override_flag": "flag", "request_info": "request_info"}
# request_info stores no invoice: it is not settled until the supplier answers
INVOICE_STATUS = {"clear": "cleared", "flag": "flagged"}


class ReviewDecision(BaseModel):
    """What a reviewer sends back. Checked here, in code, whatever screen sent it."""

    model_config = ConfigDict(extra="forbid")

    reviewer: str = Field(min_length=1, max_length=100)  # a typed name, not a login (v1)
    decision: ReviewChoice
    reason: str | None = Field(default=None, max_length=1000)

    @field_validator("reviewer", "reason", mode="before")
    @classmethod
    def strip(cls, value):
        """Trim spaces; an empty string counts as not given."""
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    @model_validator(mode="after")
    def override_needs_reason(self):
        """Refuse an override without a reason."""
        if self.decision.startswith("override") and not self.reason:
            raise ValueError(f"{self.decision} needs a reason")
        return self


def outcome(final_decision: str, review: dict | None) -> str:
    """The decision that is acted on: the gate's, unless a reviewer changed it."""
    if review is None or review["decision"] == "approve_recommendation":
        return final_decision
    return OUTCOME[review["decision"]]


def route_after_gate(state: AgentState) -> str:
    """The node after the gate: human_review when a person must look, else persist."""
    return "human_review" if state["needs_human"] else "persist"


def review_request(state: AgentState) -> dict:
    """What the reviewer is shown while the run waits. Ids and decisions, no raw text."""
    rec = state["recommendation"]
    return {
        "invoice": state["invoice"],
        "raw_decision": rec["decision"] if rec else None,
        "recommendation": state["final_decision"],
        "overrides": state["overrides"],
        "human_reasons": state["human_reasons"],
        "reasons": rec["reasons"] if rec else [],
    }


def human_review(state: AgentState) -> dict:
    """Pure: read, ask, check. No database write before interrupt() (it reruns on resume).

    A decision that fails the checks does not crash the node: LangGraph keeps every
    answer it was resumed with, so a crash would replay the same bad answer forever.
    Instead the node asks again, with the error, and the run keeps waiting. On each
    rerun the earlier answers are replayed in order, until the first valid one."""
    request = review_request(state)
    while True:
        answer = interrupt(request)
        try:
            return {"review": ReviewDecision.model_validate(answer).model_dump()}
        except ValidationError as exc:
            errors = "; ".join(e["msg"] for e in exc.errors())
            request = {**request, "error": f"decision refused: {errors}"}


@dataclass(frozen=True)
class RunStore:
    """What the finishing nodes need to write the result of one investigation."""

    conn: sqlite3.Connection  # read-write
    file_hash: str


def run_id_of(config: RunnableConfig) -> str:
    """The run id of a graph run (it is the thread id)."""
    return config["configurable"]["thread_id"]


def make_record_review(store: RunStore):
    """Build the node that writes the reviewer's decision to review_log, once."""

    def record_review(state: AgentState, config: RunnableConfig) -> dict:
        review = ReviewDecision.model_validate(state["review"])
        run_id = run_id_of(config)
        # After a crash this node can run again for the same decision: review_log is
        # append-only, so a second row could never be taken back (scenario 8).
        if has_review(store.conn, run_id):
            return {}
        append_review(store.conn, run_id, review.reviewer, review.decision, review.reason)
        return {}

    return record_review


def stored_copy(conn: sqlite3.Connection, inv: Invoice, file_hash: str, decided: str) -> int | None:
    """The stored invoice this run is a copy of, if any: then it is not stored again.

    A flag is acted on as the gate saw it: if the gate's duplicate search finds an
    earlier invoice, that is the one. In a real run (scenario 7) the model did not read
    the number of a retyped copy; the gate matched it by supplier, total and date and
    flagged it, and approving the flag stored the invoice a second time, because the
    lookup here needed the number. A clear is the reviewer saying "a new invoice": only
    the same file or the same number count then.
    """
    if decided == "flag" and (matches := find_duplicates(conn, inv, file_hash).matches):
        return matches[0].invoice_id
    return find_stored_invoice(conn, inv, file_hash)


def make_persist(store: RunStore):
    """Build the node that stores the invoice and closes the run, in one transaction."""

    def persist(state: AgentState, config: RunnableConfig) -> dict:
        run_id = run_id_of(config)
        with transaction(store.conn):
            run = load_run(store.conn, run_id)
            if run is None:
                raise LookupError(f"no run with id {run_id}")
            if run["status"] == "completed":
                return {}  # already stored: a rerun after a crash must not store it twice
            decided = outcome(state["final_decision"], state["review"])
            inv = Invoice.model_validate(state["invoice"])
            changes: dict = {"status": "completed"}
            if decided in INVOICE_STATUS:
                stored = stored_copy(store.conn, inv, store.file_hash, decided)
                if stored is not None:
                    changes["duplicate_of"] = stored  # never stored twice
                else:
                    insert_invoice(store.conn, inv, INVOICE_STATUS[decided], store.file_hash)
            update_run(store.conn, run_id, **changes)
        return {}

    return persist
