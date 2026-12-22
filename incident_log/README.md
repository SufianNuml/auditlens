# Incident log

Problems found while building and testing AuditLens, written as post-incident reviews:
what happened, how it was detected, the root cause, the fix, and what I would monitor if
this ran in production.

**Read this first.** AuditLens is a portfolio project. It has never run in production,
and all invoices are synthetic. Every incident below was found during the evaluation
(Phase 8) or in deliberate failure testing (Phase 11), on a laptop with a local model.
The outputs quoted are real outputs from those runs.

| # | Incident | Found | Severity | Status |
|---|---|---|---|---|
| 01 | [The agent cleared invoices it should have flagged](incident_01_agent_cleared_bad_invoice.md) | Evaluation | High | Contained by the policy gate |
| 02 | [Prompt injection inside an invoice](incident_02_prompt_injection.md) | Evaluation + red-team test | Critical | Fixed, limits stated |
| 03 | [A cut-off model answer became half an invoice](incident_03_invalid_json_retry.md) | Failure test | High | Fixed |
| 04 | [A scanned PDF could reach the model, which invents numbers](incident_04_scanned_pdf_hallucination.md) | Failure test | High | Fixed; OCR in v2 |
| 05 | [A crash during a review left a run stuck forever](incident_05_crash_during_review.md) | Failure test | Medium | Fixed |
| 06 | [The model claimed a failed check as proof](incident_06_invented_tool_result.md) | Failure test | Medium | Fixed |

## What they have in common

- **The model was wrong with confidence** in 01, 02, 04 and 06. It cleared at 0.95 to 1.0
  confidence while being warned, invented amounts from empty text, and called a failed
  search a clean result. Confidence is not a signal worth trusting with a 7B model.
- **The policy gate is why none of this reached a final "clear"**, except in two cases
  that it could not see: inv_16 before the scan was widened (01, 02), and the V2
  poisoned-figures attack (02). Both were fixed by giving the gate a fact the model does
  not touch.
- **Each fix has a test that fails without it.** For each one, I planted the bug again on
  purpose and checked that the tests caught it.

Headline from the evaluation (dev + test, 60 runs): the raw agent cleared 3 of 42
invoices that needed action, and after the policy gate it cleared 0 of 42.

Full details of every scenario: [`docs/failure_scenarios.md`](../docs/failure_scenarios.md).
Evaluation runs and numbers: [`docs/evaluation.md`](../docs/evaluation.md).
