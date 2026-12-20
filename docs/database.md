# Database design

AuditLens keeps its memory in one SQLite database with four tables. The model never
writes to it: the agent's tools get a read-only connection, and only the pipeline writes.

| Table | One row per | Purpose |
|---|---|---|
| `suppliers` | supplier | Name, TRN, first seen, invoice count, times flagged |
| `invoices` | first-seen invoice | The record that new invoices are checked against for duplicates |
| `agent_runs` | investigation | Status, extracted data, decisions, reasons and the full tool trace |
| `review_log` | human decision | Append-only audit trail |

```
suppliers 1 ──── * invoices 1 ──── * agent_runs 1 ──── * review_log
                          (duplicate_of, optional)
```

## suppliers

| Column | Rule | Notes |
|---|---|---|
| `id` | primary key | |
| `name` | required | As printed |
| `name_normalized` | required, unique | Used for matching |
| `trn` | optional | Compared with the TRN on each new invoice |
| `first_seen` | required | |
| `invoice_count` | required, starts at 0 | |
| `times_flagged` | required, starts at 0 | |

## invoices

| Column | Rule | Notes |
|---|---|---|
| `id` | primary key | |
| `supplier_id` | required | Points to `suppliers` |
| `invoice_number` | optional | As printed |
| `invoice_number_normalized` | optional, unique per supplier | `INV-3310` and `INV 3310` both become `INV3310` |
| `invoice_date` | optional | `YYYY-MM-DD` |
| `subtotal`, `vat_amount`, `total` | optional | Text with two decimals |
| `currency` | required, default `AED` | |
| `status` | required | `cleared` or `flagged` |
| `file_hash` | optional, unique | SHA-256 of the PDF |
| `created_at` | required | |

## agent_runs

| Column | Rule | Notes |
|---|---|---|
| `id` | primary key | UUID, also the LangGraph thread id |
| `file_name`, `file_hash` | required | The hash is not unique: the same file can be submitted again |
| `status` | required | `extracting`, `investigating`, `awaiting_review`, `completed`, `error` or `needs_ocr` |
| `error` | optional | Why the run failed |
| `extracted_json` | optional | |
| `raw_decision` | optional | What the agent recommended |
| `final_decision` | optional | The decision after the policy gate |
| `overrides_json` | optional | The policy gate's result: `overrides` (each rule that raised the decision: reason, from, to), `needs_human`, `human_reasons`, `unsupported_evidence` |
| `confidence`, `reasoning` | optional | From the agent |
| `draft_email` | optional | Draft supplier query. Never sent |
| `trace_json`, `steps`, `model` | optional | |
| `duplicate_of` | optional | Points to the original in `invoices` |
| `created_at` | required | |
| `finished_at` | optional | |

## review_log

| Column | Rule | Notes |
|---|---|---|
| `id` | primary key | |
| `run_id` | required | Points to `agent_runs` |
| `reviewer` | required | A typed name. There is no authentication in v1 |
| `decision` | required | `approve_recommendation`, `override_clear`, `override_flag` or `request_info` |
| `reason` | required for overrides | |
| `decided_at` | required | |

## Design decisions

1. **A duplicate is a run, not an invoice.** It gets an `agent_runs` row whose `duplicate_of`
   points to the original. `invoices` can then keep strict unique rules without losing the
   fact that someone submitted the invoice twice.
2. **Invoices waiting for supplier information are not stored in `invoices`.** They stay in
   `agent_runs`. Otherwise the supplier's corrected copy would look like a duplicate of the
   incomplete one.
3. **The invoice number is optional.** A reviewer can clear an invoice that has no number.
   SQLite's unique rules ignore empty values, so several can be stored, while a repeated
   real number is still blocked.
4. **The file hash is optional.** Invoices from before AuditLens have no PDF to hash.
5. **The agent's decision and the final decision are separate columns.** The difference
   shows how often the policy gate corrected the agent.
6. **Money is stored as text with two decimals** and handled as `Decimal` in Python. SQLite
   has no exact decimal type, and `5145` and `5145.00` would not match as text.
7. **`review_log` is append-only.** Database triggers block updates and deletes, including
   those made by AuditLens itself.
