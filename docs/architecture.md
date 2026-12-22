# Architecture

![AuditLens architecture and trust boundaries](architecture_diagram.png)

Everything runs on one machine. The model (qwen2.5:7b) runs in Ollama on localhost, and
there is no cloud API, so invoice text never leaves the computer.

## Trust boundaries

The colours in the diagram show how much each part is trusted.

| Colour | Trust | Parts | What it means |
|---|---|---|---|
| Red | **Untrusted input** | The supplier PDF | Every printed word, including supplier names and line descriptions, may be written by an attacker. |
| Orange | **Untrusted output** | Extraction LLM, investigation agent | Whatever the model says is checked, recomputed or overruled by code. It only ever *recommends*. |
| Green | **Trusted: deterministic code** | Upload checks, PDF reader, pre-flight facts, policy gate, record and persist | Plain Python: the same input always gives the same answer, and it is tested. |
| Blue | **Read-only access** | The four tools | The tools get a SQLite connection opened with `mode=ro`. A tool cannot change a supplier's history or delete a past decision, even if the model asks it to. |
| Purple | **A person decides** | Human review | A reviewer makes the final call on every run the gate sends to them. |

## The parts, two sentences each

**Supplier PDF.** The invoice a supplier sends, uploaded on the Investigate page of the
Streamlit app. It is treated as hostile: it can contain text written to fool the model.

**Upload checks** (`reader/upload.py`). The file is refused if it is empty, too large, or
does not start with the `%PDF-` bytes, and it is saved as `<uuid>.pdf`, so the uploaded
name is never used as a path. If the same file (same SHA-256) was investigated before, the
new upload is linked to the earlier run instead of being investigated again.

**PDF reader** (`reader/pdf.py`). PyMuPDF takes the text from at most 5 pages. If any page
is a scan (mostly picture, almost no text), the run stops as `needs_ocr` and the model is
never called, because a model given no text invents numbers.

**Extraction LLM** (`reader/extractor.py`). The model turns the raw text into the invoice
fields (supplier, TRN, number, date, line items, subtotal, VAT, total), validated by a
Pydantic schema and parsed as strict JSON. A bad answer gets 2 retries, with feedback in
our own words that never quotes the model or the invoice back to it.

**Pre-flight facts** (`agent/state.py`, `reader/validators.py`, `reader/injection.py`).
Code works out facts about the invoice before the agent starts: missing fields, text that
looks like instructions, amounts that are not printed in the PDF, and a field stated with
two different amounts. These facts go to the agent and to the policy gate.

**Investigation agent** (`agent/graph.py`, LangGraph). The model sees the typed fields and
the facts, never the raw PDF text, and decides which tools to call and in what order. It
has at most 8 steps, a repeated identical call ends the loop, and it finishes with a
structured recommendation: decision, confidence, reasons and evidence.

**Four tools** (`tools/`). `verify_calculations` checks the arithmetic,
`search_duplicates` looks for an earlier copy, `get_supplier_history` returns the
supplier's past record, and `draft_supplier_query` writes an email to the supplier that is
never sent. Each tool returns a result marked as worked or failed, and the database tools
only have a read-only connection.

**Policy gate** (`agent/policy.py`). Plain code recomputes the key facts itself
(arithmetic, duplicates, missing fields, supplier and TRN), adds the pre-flight facts, and
sets the final decision, which can only be the same as the agent's or stricter: never from
flag to clear.
It counts as evidence only tools that worked, and if its own checks fail it fails closed:
the run is flagged and sent to a person.

**Human review** (`agent/review.py`). When the gate finds a reason, the run pauses with
LangGraph's `interrupt()` and appears in the Review Queue. The reviewer approves or
overrides, and an override must have a written reason.

**checkpoints.db** (`agent/checkpoint.py`). A paused run is saved as a LangGraph thread
whose id is the run id, written before each next step starts, so it survives a restart.
If the app crashed in the middle of a decision, `recover()` finishes the run with the
decision already on record when the app starts.

**Record and persist** (`agent/review.py`, `db/repo.py`). The reviewer's decision is
written once to `review_log`, and the invoice is stored once, in one transaction that also
updates the supplier's counts and closes the run. Both steps are safe to run again after a
crash.

**auditlens.db** (`db/schema.sql`). SQLite holds suppliers, invoices, every agent run with
its full trace, and the review log. Database triggers refuse any update or delete on
`review_log`, so the audit trail can only grow.

## How a decision is made: one example

An invoice from a known supplier prints VAT of 340.00 on a subtotal of 1,800.00 (5% is
90.00).

1. The upload checks pass, and the reader finds a text PDF.
2. The extraction LLM reads the fields: subtotal 1,800.00, VAT 340.00, total 2,140.00.
3. Pre-flight finds nothing unusual: all fields are present and every amount is printed in
   the PDF.
4. The agent calls `verify_calculations` (which reports the VAT error),
   `search_duplicates` and `get_supplier_history`. It recommends **flag**.
5. The policy gate recomputes the VAT, finds the same error, and keeps **flag**. Because
   the invoice is flagged, the run pauses for a person.
6. A reviewer opens the Review Queue, reads the report (each check, the agent's reasons and
   the tool trace) and approves the flag.
7. The decision goes to `review_log`, the invoice is stored as flagged, and the run is
   closed.

If the model had said **clear** at step 4, for example because text in the PDF told it
to, nothing would change from step 5 on: the gate computes the VAT itself. That is the
point of the design. The evaluation shows it: the raw agent cleared 3 of 42 invoices that
needed action, and after the gate 0 of 42 (`docs/evaluation.md`).

## More detail

- Agent graph and stopping rules: [`agent.md`](agent.md)
- Threat model and each guardrail: [`guardrails.md`](guardrails.md)
- Tool inputs and outputs: [`tool_contracts.md`](tool_contracts.md)
- Database tables: [`database.md`](database.md)
- What broke and how it was fixed: [`../incident_log/`](../incident_log/README.md)

## Changing the diagram

The diagram is drawn by `scripts/make_architecture_diagram.py`, which writes
`docs/architecture_diagram.svg`. To make the PNG, take a screenshot of the SVG with a
headless browser, for example:

```
python scripts/make_architecture_diagram.py
msedge --headless --hide-scrollbars --force-device-scale-factor=1.5 --window-size=1510,990 --screenshot=docs/architecture_diagram.png docs/architecture_diagram.svg
```
