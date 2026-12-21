"""Investigate one PDF from start to end, without any UI: the single entry point used by
the evaluation (Phase 8) and later by the app.

PDF checks -> text -> (scanned? stop) -> LLM extraction -> pre-flight -> agent -> gate.
Every run is saved as an agent_runs row with its trace, as in the app.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import httpx

from auditlens.agent.graph import make_graph
from auditlens.agent.policy import policy_gate
from auditlens.agent.run import investigate
from auditlens.agent.state import build_preflight, initial_state
from auditlens.config import settings
from auditlens.db.repo import connect, create_run, update_run
from auditlens.reader.extractor import extract_invoice
from auditlens.reader.pdf import extract_text, is_probably_scanned, sha256_file
from auditlens.reader.upload import validate_upload
from auditlens.tools import RunContext, build_tools

# Not the invoice's fault: stop the whole evaluation instead of scoring a wrong answer.
UNREACHABLE = (ConnectionError, httpx.ConnectError)


@dataclass
class RunResult:
    run_id: str
    status: str  # needs_ocr | investigating (waits for human review, Phase 9) | error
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


class Pipeline:
    def __init__(
        self,
        llm,
        db_path: str,
        max_steps: int = settings.max_agent_steps,
        on_entry: Callable[[dict], None] | None = None,
    ):
        self.llm = llm
        self.db_path = db_path
        self.max_steps = max_steps
        self.on_entry = on_entry

    def run(self, pdf_path: str | Path, display_name: str | None = None) -> RunResult:
        """Raises UploadRejected for a file that fails the upload checks (no run is
        created) and lets "Ollama cannot be reached" through. Any other failure is saved
        in the run (status 'error') and returned, so one bad invoice does not stop a
        batch."""
        path = str(pdf_path)
        validate_upload(path)
        file_hash = sha256_file(path)
        rw = connect(self.db_path)
        ro = connect(self.db_path, read_only=True)  # the tools only ever get this one
        run_id = create_run(rw, display_name or Path(path).name, file_hash)
        result = RunResult(run_id=run_id, status="extracting")
        try:
            self._investigate(path, file_hash, rw, ro, result)
        except UNREACHABLE:
            update_run(rw, run_id, status="error", error="model server unreachable")
            raise
        except Exception as exc:  # noqa: BLE001 - recorded in the run and the result
            result.status = "error"
            result.error = f"{type(exc).__name__}: {exc}"[:500]
            update_run(rw, run_id, status="error", error=result.error)
        finally:
            ro.close()
            rw.close()
        return result

    def _investigate(self, path: str, file_hash: str, rw, ro, result: RunResult) -> None:
        text = extract_text(path)
        if is_probably_scanned(text):  # the model never sees it
            result.status = "needs_ocr"
            update_run(rw, result.run_id, status="needs_ocr")
            return

        def count_retry(_error: str) -> None:
            result.extraction_retries += 1

        inv = extract_invoice(text, self.llm, on_retry=count_retry)
        result.invoice = inv.model_dump(mode="json")
        update_run(rw, result.run_id, extracted_json=result.invoice)

        preflight = build_preflight(inv, text)
        ctx = RunContext(
            invoice=inv, file_hash=file_hash, ungrounded_amounts=preflight.ungrounded_amounts
        )
        gate = partial(policy_gate, conn_ro=ro, file_hash=file_hash)
        graph = make_graph(self.llm, build_tools(ctx, ro, self.llm), gate, self.max_steps)
        final = investigate(
            graph,
            initial_state(inv, preflight),
            rw,
            result.run_id,
            settings.ollama_model,
            on_entry=self.on_entry,
        )

        rec = final["recommendation"]
        result.status = "investigating"
        result.raw_decision = rec["decision"] if rec else None
        result.final_decision = final["final_decision"]
        result.overrides = final["overrides"]
        result.needs_human = final["needs_human"]
        result.human_reasons = final["human_reasons"]
        result.tools_called = [name for name, _args in final["tool_calls_made"]]
        result.steps = final["steps"]
        result.stop_reason = final["stop_reason"]
