"""Investigate one PDF from start to end, without any UI: the single entry point used by
the evaluation (Phase 8) and later by the app.

PDF checks -> text -> (scanned? stop) -> LLM extraction -> pre-flight -> agent -> gate.
Every run is saved as an agent_runs row with its trace, as in the app.

With a checkpointer (the app), the run goes on: it is stored at once ('completed') or
waits for a person ('awaiting_review') until resume() is called with their decision.
Without one (the evaluation), it stops after the gate ('investigating') and stores no
invoice, so every evaluation run sees the same database.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import httpx
from pydantic import ValidationError

from auditlens.agent.graph import make_graph
from auditlens.agent.policy import policy_gate
from auditlens.agent.review import RunStore, outcome
from auditlens.agent.run import ReviewNotPending, finish_recorded, investigate, resume_review
from auditlens.agent.state import build_preflight, initial_state
from auditlens.config import settings
from auditlens.db.repo import SAME_FILE, connect, create_run, list_runs, load_run, now, update_run
from auditlens.db.repo import original_run as find_original_run
from auditlens.logging_setup import event
from auditlens.reader.extractor import extract_invoice
from auditlens.reader.pdf import extract_text, looks_scanned, sha256_file
from auditlens.reader.upload import validate_upload
from auditlens.tools import RunContext, build_tools


def since(started: float) -> float:
    """Seconds since started, rounded to hundredths."""
    return round(time.perf_counter() - started, 2)


class NoModel:
    """Stands in for the model when a run is resumed: only the nodes after the gate run,
    and none of them asks the model. A reviewer does not need Ollama to decide. If a
    model call ever happened while resuming, it fails loudly instead of re-investigating.
    """

    def bind_tools(self, tools):
        """Nothing to bind: return itself."""
        return self

    def with_structured_output(self, schema):
        """Nothing to set up: return itself."""
        return self

    def invoke(self, *args, **kwargs):
        """Refuse: no model call is allowed while a review is resumed."""
        raise RuntimeError("the model must not be called while resuming a review")


# Not the invoice's fault: stop the whole evaluation instead of scoring a wrong answer.
# Two ways, both seen for real in docs/failure_scenarios.md (scenario 3):
NOT_REACHED = (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout)  # never connected
DROPPED = (httpx.RemoteProtocolError, httpx.ReadError)  # Ollama stopped while answering
UNREACHABLE = NOT_REACHED + DROPPED
UNREACHABLE_ERROR = "model server unreachable"
DROPPED_ERROR = "model server stopped while answering"


@dataclass
class RunResult:
    """What one run of the pipeline produced."""

    run_id: str
    # needs_ocr | error | completed | awaiting_review | investigating (no checkpointer)
    status: str
    invoice: dict | None = None  # the extracted invoice, as JSON values
    raw_decision: str | None = None  # the agent's answer, before the gate
    final_decision: str | None = None  # after the policy gate
    overrides: list[dict] = field(default_factory=list)
    needs_human: bool | None = None
    human_reasons: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)  # in order, as the model asked
    steps: int = 0
    stop_reason: str | None = None  # no_more_tools | repeated_call | step_limit
    extraction_retries: int = 0  # invalid extraction answers that were sent back
    error: str | None = None
    same_file_as: str | None = None  # the original run, when this file was sent before


class Pipeline:
    """One invoice from file to decision: checks, reading, extraction, agent and gate."""

    def __init__(
        self,
        llm,
        db_path: str,
        max_steps: int = settings.max_agent_steps,
        on_entry: Callable[[dict], None] | None = None,
        checkpointer=None,
        on_stage: Callable[[str], None] | None = None,
    ):
        """checkpointer: from agent.checkpoint.open_checkpointer. The caller opens and
        closes it; give the same one (or the same file) to resume a run later."""
        self.llm = llm
        self.db_path = db_path
        self.max_steps = max_steps
        self.on_entry = on_entry
        # called with "reading", "extracting", "investigating" as each slow stage starts
        self.on_stage = on_stage or (lambda _stage: None)
        self.checkpointer = checkpointer

    def run(self, pdf_path: str | Path, display_name: str | None = None) -> RunResult:
        """Raises UploadRejected for a file that fails the upload checks (no run is
        created) and lets "Ollama cannot be reached" through. Any other failure is saved
        in the run (status 'error') and returned, so one bad invoice does not stop a
        batch."""
        path = str(pdf_path)
        validate_upload(path)
        file_hash = sha256_file(path)
        name = display_name or Path(path).name
        if (original := self.original_run(file_hash)) is not None:
            return self.record_same_file(name, file_hash, original)
        rw = connect(self.db_path)
        ro = connect(self.db_path, read_only=True)  # the tools only ever get this one
        run_id = create_run(rw, name, file_hash)
        result = RunResult(run_id=run_id, status="extracting")
        started = time.perf_counter()
        event("run_started", run_id)
        try:
            self._investigate(path, file_hash, rw, ro, result)
        except UNREACHABLE as exc:
            lost = DROPPED_ERROR if isinstance(exc, DROPPED) else UNREACHABLE_ERROR
            update_run(rw, run_id, status="error", error=lost)
            event("run_error", run_id, error_type=type(exc).__name__, duration_s=since(started))
            raise
        except Exception as exc:  # noqa: BLE001 - recorded in the run and the result
            result.status = "error"
            result.error = f"{type(exc).__name__}: {exc}"[:500]
            update_run(rw, run_id, status="error", error=result.error)
            event("run_error", run_id, error_type=type(exc).__name__, duration_s=since(started))
        else:
            event(
                "run_finished",
                run_id,
                status=result.status,
                decision=result.final_decision,
                steps=result.steps,
                duration_s=since(started),
            )
        finally:
            ro.close()
            rw.close()
        return result

    def original_run(self, file_hash: str) -> dict | None:
        """The run that already investigated this exact file, if any (repo.original_run)."""
        conn = connect(self.db_path, read_only=True)
        try:
            return find_original_run(conn, file_hash)
        finally:
            conn.close()

    def record_same_file(self, name: str, file_hash: str, original: dict) -> RunResult:
        """A file sent again: stored as its own run that points to the original, with no
        model call (Phase 11, scenario 7). Final decision flag: the same file must not be
        acted on twice. Its invoice, if stored, is the original's: duplicate_of."""
        rw = connect(self.db_path)
        try:
            run_id = create_run(rw, name, file_hash)
            event("run_started", run_id)
            stored = rw.execute(
                "SELECT id FROM invoices WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            entry = {
                "seq": 1,
                "at": now(),
                "elapsed_s": 0.0,
                "node": "pipeline",
                "event": SAME_FILE,
                "original_run": original["id"],
                "original_status": original["status"],
            }
            update_run(
                rw,
                run_id,
                status="completed",
                final_decision="flag",
                duplicate_of=stored["id"] if stored else None,
                trace_json=[entry],
                steps=0,
            )
            event("run_finished", run_id, status="completed", decision="flag", steps=0)
        finally:
            rw.close()
        return RunResult(
            run_id=run_id, status="completed", final_decision="flag", same_file_as=original["id"]
        )

    def _investigate(self, path: str, file_hash: str, rw, ro, result: RunResult) -> None:
        self.on_stage("reading")
        text = extract_text(path)
        if looks_scanned(path, text):  # the model never sees it
            result.status = "needs_ocr"
            update_run(rw, result.run_id, status="needs_ocr")
            return

        def count_retry(_error: str) -> None:
            result.extraction_retries += 1

        self.on_stage("extracting")
        inv = extract_invoice(text, self.llm, on_retry=count_retry)
        result.invoice = inv.model_dump(mode="json")
        update_run(rw, result.run_id, extracted_json=result.invoice)

        preflight = build_preflight(inv, text)
        ctx = RunContext(
            invoice=inv, file_hash=file_hash, ungrounded_amounts=preflight.ungrounded_amounts
        )
        graph = self._graph(build_tools(ctx, ro, self.llm), file_hash, rw, ro)
        self.on_stage("investigating")
        final = investigate(
            graph,
            initial_state(inv, preflight),
            rw,
            result.run_id,
            settings.ollama_model,
            on_entry=self.on_entry,
        )

        rec = final["recommendation"]
        result.status = load_run(rw, result.run_id)["status"]
        result.raw_decision = rec["decision"] if rec else None
        result.final_decision = final["final_decision"]
        result.overrides = final["overrides"]
        result.needs_human = final["needs_human"]
        result.human_reasons = final["human_reasons"]
        result.tools_called = [name for name, _args in final["tool_calls_made"]]
        result.steps = final["steps"]
        result.stop_reason = final["stop_reason"]

    def _graph(self, tools, file_hash: str, rw, ro, llm=None):
        gate = partial(policy_gate, conn_ro=ro, file_hash=file_hash)
        store = RunStore(conn=rw, file_hash=file_hash) if self.checkpointer else None
        return make_graph(
            llm or self.llm,
            tools,
            gate,
            self.max_steps,
            checkpointer=self.checkpointer,
            store=store,
        )

    def recover(self) -> list[str]:
        """Close every run whose decision was recorded but whose process stopped before
        the run was closed (Phase 11, scenario 8). Called when the app and the review
        tool start. Returns the ids of the runs it finished."""
        if self.checkpointer is None:
            return []
        rw = connect(self.db_path)
        ro = connect(self.db_path, read_only=True)
        finished = []
        try:
            for run in list_runs(rw, "awaiting_review"):
                graph = self._graph([], run["file_hash"], rw, ro, llm=NoModel())
                try:
                    if finish_recorded(graph, rw, run["id"], self.on_entry) is not None:
                        finished.append(run["id"])
                except Exception as exc:  # noqa: BLE001 - one broken run must not stop the rest
                    event("run_error", run["id"], error_type=type(exc).__name__)
        finally:
            ro.close()
            rw.close()
        return finished

    def resume(self, run_id: str, reviewer: str, decision: str, reason: str | None = None) -> dict:
        """Apply a reviewer's decision to a run that waits for one; returns the run row.

        Raises pydantic.ValidationError for a decision that breaks the rules (nothing is
        changed), LookupError for an unknown run, ReviewNotPending for a run that is
        not waiting. Works after a restart: the paused state is read from the checkpoints.
        """
        if self.checkpointer is None:
            raise ValueError("resuming a run needs the checkpointer it was paused with")
        rw = connect(self.db_path)
        ro = connect(self.db_path, read_only=True)
        try:
            run = load_run(rw, run_id)
            if run is None:
                raise LookupError(f"no run with id {run_id}")
            # only the nodes after the gate run again: no tools and no model are needed
            graph = self._graph([], run["file_hash"], rw, ro, llm=NoModel())
            answer = {"reviewer": reviewer, "decision": decision, "reason": reason}
            started = time.perf_counter()
            try:
                final = resume_review(graph, rw, run_id, answer, on_entry=self.on_entry)
            except (ValidationError, ReviewNotPending):
                raise  # a refused decision: the run is unchanged, nothing failed
            except Exception as exc:
                event("run_error", run_id, error_type=type(exc).__name__, duration_s=since(started))
                raise
            run = load_run(rw, run_id)
            event(
                "run_finished",
                run_id,
                status=run["status"],
                decision=outcome(final["final_decision"], final["review"]),
                steps=final["steps"],
                duration_s=since(started),
            )
            return run
        finally:
            ro.close()
            rw.close()
