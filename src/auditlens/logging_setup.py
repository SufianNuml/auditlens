"""Structured logs: one JSON object per line, each with the run id, so one invoice's whole
journey is found with a single search (grep '"run_id": "<id>"').

Events (the message is the event name):
  run_started      a PDF was accepted and a run created
  tool_called      tool                       the agent asked for a tool
  gate_override    from_decision, decision    the policy gate made the decision stricter
  awaiting_review  decision                   the run waits for a person
  review_recorded  decision                   a reviewer decided (the choice, not the name)
  run_finished     status, decision, steps, duration_s
  run_error        error_type, duration_s

Logs hold ids, counts and decisions only: never invoice text, extracted fields, tool
arguments, reasons, reviewer names or model answers. Those are in the database, which has
its own access rules; logs are copied to more places. Only the fields in FIELDS are
written, so a careless extra=... cannot leak anything else.

No hosted tracing service is used: it would send prompts and invoice data to a third
party, against "the data never leaves your machine".
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import TextIO

LOGGER = "auditlens"
FIELDS = (
    "run_id",
    "tool",
    "steps",
    "status",
    "decision",
    "from_decision",
    "duration_s",
    "error_type",
)
EVENTS = frozenset(
    {
        "run_started",
        "tool_called",
        "gate_override",
        "awaiting_review",
        "review_recorded",
        "review_recovered",  # a decision recorded before a crash, applied at restart
        "run_finished",
        "run_error",
    }
)

log = logging.getLogger(LOGGER)


class JsonFormatter(logging.Formatter):
    """Formats each log record as one JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        """Time, level, event, run id and the allowed extra fields; for an error, its type only."""
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
            "run_id": getattr(record, "run_id", None),
        }
        for key in FIELDS[1:]:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info and record.exc_info[0] is not None:
            payload["error_type"] = record.exc_info[0].__name__  # the type, not the message
        return json.dumps(payload, default=str)


def setup_logging(level: int | str = logging.INFO, stream: TextIO | None = None) -> None:
    """Send auditlens logs as JSON lines to stream (stderr by default). Safe to call
    again: the handler is replaced, not added twice. Other libraries' logs are left
    alone (they could print request details)."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler.set_name("auditlens-json")
    for old in [h for h in log.handlers if h.get_name() == "auditlens-json"]:
        log.removeHandler(old)
    log.addHandler(handler)
    log.setLevel(level)
    log.propagate = False


def event(name: str, run_id: str | None, **fields) -> None:
    """Log one event. Only known events and known fields: anything else is a bug."""
    if name not in EVENTS:
        raise ValueError(f"unknown log event {name!r}")
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"fields not allowed in logs: {sorted(unknown)}")
    level = logging.ERROR if name == "run_error" else logging.INFO
    log.log(level, name, extra={"run_id": run_id, **fields})
