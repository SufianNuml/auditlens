# Tool contracts

The agent investigates one invoice with four tools. This page defines what each tool takes,
what it returns and what it must never do.

| Tool | Question it answers | Uses AI |
|---|---|---|
| `verify_calculations` | Do the amounts add up? | No |
| `search_duplicates` | Have we received this invoice before? | No |
| `get_supplier_history` | Do we know this supplier? | No |
| `draft_supplier_query` | What should we ask the supplier? | Yes, with a template fallback |

## Rules for every tool

1. **The model never types amounts, names or ids.** Tools are built for one run and already
   hold that run's invoice. Three tools take no arguments. `draft_supplier_query` takes only
   codes from a fixed list.
2. **Every tool returns a `ToolResult`**, sent to the model as JSON.
3. **Tools never raise an error to the model.** A failure comes back as `ok=false` with a
   message, so the agent can react and the policy gate can see it.
4. **Tools are read-only.** They use the read-only database connection. No tool can send,
   approve, pay or edit anything.
5. **Python does the checking.** The model interprets results. It never calculates them.
6. **The description is the interface.** The model chooses a tool by its name and
   description, so each one says when to use the tool and what it returns.
7. **A check that could not run is reported.** It is listed in `not_checked`, never silently
   treated as passed.

## How the tools are built

`build_tools(ctx, conn_ro, llm)` in `src/auditlens/tools/__init__.py` creates the four tools
for one run. `ctx` is a `RunContext` made by the pipeline, never by the model:

| Field | Meaning |
|---|---|
| `invoice` | The validated `Invoice` from extraction |
| `file_hash` | SHA-256 of the uploaded PDF |
| `ungrounded_amounts` | Amounts not found in the PDF text, from the pre-flight check |

The raw PDF text is not in the context, so no tool can pass it to the model.

## ToolResult

| Field | Type | Meaning |
|---|---|---|
| `ok` | true / false | Whether the tool ran. A tool that finds a problem is still `ok=true` |
| `summary` | text | One sentence with the finding |
| `data` | object | The details listed for each tool below |
| `error` | text or null | Set only when `ok=false`: the error type and message |

## verify_calculations

**Use when** the amounts on the invoice need checking.

**Input:** none.

| Data | Meaning |
|---|---|
| `passed` | True when no issue was found |
| `issues` | Each problem, with the expected and the printed amount |
| `not_checked` | Checks that could not run because a value is missing |
| `ungrounded_amounts` | Extracted amounts that do not appear in the PDF text |

It checks each line total, the subtotal, the VAT rate, the VAT amount and the grand total,
with a tolerance of 0.01.

- A VAT rate other than the configured 5% is an issue, even when the VAT amount matches that
  rate. Some UAE supplies are legitimately zero-rated. In v1 those go to a person too.
- If an amount is in `ungrounded_amounts`, the extraction may have misread it. If the list
  is empty, the subtotal, VAT and total are as printed, so an error in them is the supplier's.

**Fails when:** it has no failure of its own. An unexpected error comes back as `ok=false`.

**Cannot:** correct an amount, or decide whether the invoice is acceptable.

**Code:** `tools/calculations.py`

## search_duplicates

**Use when** checking whether the invoice was submitted before.

**Input:** none.

| Data | Meaning |
|---|---|
| `matches` | Earlier invoices: id, number, date, total, supplier and the reason for the match |
| `not_checked` | Match levels that could not run because a value is missing |

| Reason, strongest first | Rule |
|---|---|
| `same_file` | Identical file hash |
| `same_supplier_and_number` | Same supplier and invoice number, ignoring case, spaces and symbols |
| `same_supplier_total_date` | Same supplier, total and date, with a different number |

"Same supplier" means the same name, ignoring case, spacing, dots and commas, or the same TRN.
Only invoices already stored in the database are searched, not ones still waiting for review.

**Fails when:** the database cannot be read, for example when a table is missing. The result
is `ok=false` with the database error.

**Cannot:** find typing mistakes or similar amounts. Fuzzy matching is planned for v2.

**Code:** `tools/duplicates.py`

## get_supplier_history

**Use when** the supplier may be new, or another check found a problem.

**Input:** none.

| Data | Meaning |
|---|---|
| `is_new_supplier` | True when neither the name nor the TRN is on record |
| `matched_by` | `name` or `trn`: how the supplier was recognised |
| `name_on_record` | The supplier's name as stored |
| `invoice_count`, `times_flagged` | Zero for a new supplier |
| `first_seen`, `last_invoice_date`, `average_total` | Null for a new supplier |
| `trn_matches` | False when the TRN differs from the one on record, null when either is missing |

The name is looked up first, ignoring case, spacing, dots and commas. If no name matches, the
TRN is tried, so a misread name still finds the supplier.

An unknown supplier is a normal answer, not an error. Two results are warning signs:
`trn_matches` false (someone may be using a real supplier's name) and `matched_by` `trn`
(the same tax number under a different name).

**Fails when:** the database cannot be read. The result is `ok=false` with the database error.

**Cannot:** say whether a supplier is trustworthy, or look anything up outside the database.

**Code:** `tools/supplier_history.py`

## draft_supplier_query

**Use when** information is missing and only the supplier can provide it.

**Input:** `issues`, one or more of these codes. Free text is not accepted.

| Code | Asks the supplier for |
|---|---|
| `missing_trn` | Their Tax Registration Number |
| `invalid_trn` | A corrected TRN, because the printed one is not 15 digits |
| `missing_invoice_number` | The invoice number |
| `missing_invoice_date` | The invoice date |
| `missing_amounts` | The missing line items, subtotal, VAT or total |
| `calculation_mismatch` | Confirmation of amounts that do not add up |
| `possible_duplicate` | Confirmation of whether this is a new invoice |

| Data | Meaning |
|---|---|
| `draft` | The email text |
| `used_template` | True when the fixed template was used instead of the AI's text |
| `issues` | The codes asked about, without repeats |

The AI gets only the fixed sentence for each code. No text from the invoice reaches it, not
even the supplier name or invoice number: the supplier writes those, so they could carry
instructions. Python adds the greeting, the invoice number and the sign-off around the AI's
text. If the AI's text is empty, too long, or mentions bank details, links or email
addresses, the fixed template is used instead.

**Fails when:** the codes are missing, empty or not in the list above. The result is
`ok=false` and names the allowed codes. A failed AI call is not a failure: the template is
used and `used_template` is true.

**Cannot:** send the email. There is no send function anywhere in AuditLens. The pipeline
saves the draft with the run, and an employee decides what to do with it.

**Code:** `tools/supplier_query.py`

## What the policy gate does with the results

This is built in Phase 7.

The agent may skip a tool or ignore what it found. After the agent finishes, plain Python
repeats the calculation and duplicate checks. The gate can only make a decision stricter.
Any `ok=false`, `not_checked` or `ungrounded_amounts` result sends the invoice to a person.

## Tests

Each tool has its own test file: `test_calculations.py`, `test_duplicates.py`,
`test_supplier_history.py` and `test_supplier_query.py`. `test_tools.py` tests the tools as
the agent calls them, including the four-tool allowlist and failures that come back as
`ok=false`. Run them with `pytest --cov=auditlens.tools`.
