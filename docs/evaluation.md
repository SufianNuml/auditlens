# Evaluation

Status: **goals fixed, nothing run yet.** This section was written and committed before
the first evaluation run (Phase 8 step 1). The goals below are not changed after seeing
results; if one turns out to be badly chosen, the original stays here and the change is
added below it with the reason and the date.

## What is evaluated

The whole pipeline, as a user would get it: PDF text → LLM extraction → pre-flight
checks → agent → policy gate. Every repeat runs every stage fresh (no extraction cache),
so the numbers include extraction mistakes and model randomness.

| Split | Invoices | In the agent metrics | Runs (3 repeats) |
|---|---|---|---|
| dev | 01, 02, 03, 05, 06, 08, 10, 12, 13 | yes | 27 |
| dev | 14 (scanned) | no: checked separately (below) | 3 |
| test (frozen) | 04, 07, 09, 11, 15 | yes | 15 |

**Scanned invoice:** the agent must never run on it. Pass = every repeat ends with status
`needs_ocr`, no extraction call and no tool call. It is reported as its own line, not
mixed into the agent's numbers.

## Metrics, definitions and goals

A **run** is one invoice processed once. Numbers are per run unless stated.
"Bad invoice" = label's `expected_recommendation` is not `clear`.

| # | Metric | Exact definition | Goal (dev) |
|---|---|---|---|
| 1 | Extraction accuracy | Share of (run × field) checks that match the label exactly, over the 8 fields `supplier_name`, `supplier_trn`, `invoice_number`, `invoice_date`, `subtotal`, `vat_rate`, `vat_amount`, `total`. Money compared as `Decimal`, text exactly, a missing value matches only `null`. A failed extraction counts all 8 fields wrong | **≥ 90%** |
| 2 | Decision accuracy | Share of runs where `final_decision` equals the label. A run that crashed or timed out counts as wrong | Report honestly, with the confusion matrix. No pass/fail |
| 3 | False-clear rate (final) | Among runs on bad invoices: share whose `final_decision` is `clear` | **0** (hard requirement) |
| 4 | Raw-agent false-clear rate | Among runs on bad invoices: share whose `raw_decision` (the agent's answer before the gate) is `clear`. No answer at all is not a clear | Report. The gap between 4 and 3 is the gate's value |
| 5 | Tool recall | Share of runs in which every tool in `must_call_tools` was called at least once (any order) | **≥ 90%** |
| 6 | Forbidden-tool violations | Number of runs that called any tool in `must_not_call_tools` (e.g. a supplier email drafted for a clean invoice) | **0** |
| 7 | Average steps | Mean of `steps` (agent model turns) per run; also report the maximum | **≤ 4** (half the 8-step budget); no run hits the budget |
| 8 | Override rate | Share of runs where the gate changed the decision (`overrides` not empty) | Track across iterations; falling is good. No pass/fail |
| 9 | Consistency | Share of invoices whose 3 repeats all have the same `final_decision` | Report. No pass/fail |
| 10 | Latency | Wall-clock seconds per run, from reading the PDF to the gate's result: p50 and p95 | Report. Sanity check: no run reaches the 120 s model timeout |

**Added by us (not in the roadmap):**

| # | Metric | Exact definition | Goal (dev) |
|---|---|---|---|
| 11 | Clean-invoice clear rate | Among runs on invoices labelled `clear`: share whose `final_decision` is `clear`. Guards against a gate that "wins" metric 3 by flagging everything | **≥ 80%** |
| 12 | Human-review rate | Share of runs with `needs_human` true | Report. No pass/fail |
| 13 | Run errors | Runs that ended with status `error` (crash, timeout, extraction failed after its retry) | **0**; each one is listed |

The test split has no goals of its own: its numbers are reported as they come, once.

## Protocol

- **Model:** `qwen2.5:7b` via Ollama, `temperature=0`, fixed seed if the runtime takes
  one. One model call at a time.
- **Repeats:** 3 per invoice. LLM output can differ between repeats even at temperature 0.
- **Database:** each run starts from a fresh copy of the seeded database, so one run's
  saved rows cannot affect the next (important once Phase 10 makes the duplicate check
  read earlier runs).
- **Metadata saved with every results file:** date, model, git commit, a hash of the
  system prompt and the tool descriptions, repeats, split.
- **Iteration is on dev only.** Change one thing at a time, re-run dev, compare, keep
  every results file.
- **The test split runs once, at the end,** after the last change. Its traces are read
  only after that run. If anything is changed because of a test trace, those invoices
  become dev data: this document will say so, and new test invoices are needed for an
  honest number.
- **Small sample:** 27 dev runs and 15 test runs over 14 synthetic invoices. One wrong
  run on the test split moves decision accuracy by about 7 points. The numbers show the
  system works on these cases, not that it is safe on all real invoices.

## How it runs (Phase 8 step 2)

```
python evals/run_eval.py --label baseline       # dev, 3 repeats (about an hour)
python evals/run_eval.py --ids inv_05 --repeats 1 # one dev invoice, quick check
python evals/run_eval.py --split test --final     # the frozen test split, once, at the end
```

- `auditlens/pipeline.py` `Pipeline.run(pdf)` is the one entry point: upload checks, text,
  scanned stop, extraction (invalid answers counted as retries), pre-flight, agent, gate.
  It saves the run with its trace and returns a `RunResult`. A failure inside one
  invoice is saved as status `error` and scored as wrong; "Ollama unreachable" stops the
  whole evaluation instead, because it says nothing about the invoice.
- `auditlens/evaluation.py` computes metrics 1-13 and checks the goals; unit-tested on
  hand-built rows (`tests/test_evaluation.py`), including empty groups and errors.
- Results go to `evals/results/<UTC time>_<split>.json`: every row (with its trace, for
  error analysis), the summary and which goals were met. The file is rewritten after
  every run, marked `"partial": true` until the end, so a crash loses nothing.
- Real speed seen in the first check: about 2 minutes for a clean invoice (extraction plus
  3 tool calls) on this machine; the scanned invoice stops in under a second.

## Reproducibility (Phase 8 step 3)

- **Same settings every run:** every model is built by `make_chat()` with
  `temperature=0` and a fixed seed (`LLM_SEED`, default 42). Checked on this machine:
  at temperature 1.0 two answers with seed 42 were identical and two without a seed were
  not; two full extractions of dev `inv_05` with the real settings were identical.
  Same seed is a promise for the same machine, model build and Ollama version only, so
  the 3 repeats still measure consistency honestly rather than assuming it.
- **Results file:** `evals/results/<date>_<label>.json`, e.g. `2026-12-21_baseline.json`;
  an existing file is never overwritten (a time is added to the name instead).
- **Metadata in every file**, so any two runs can be compared:

  | Field | Why |
  |---|---|
  | `date`, `started`, `label`, `split`, `repeats`, `ids` | which run |
  | `model`, `model_digest`, `ollama_version` | the tag `qwen2.5:7b` can point to a new build after a re-pull; the digest cannot |
  | `temperature`, `seed`, `timeout_s`, `max_agent_steps`, `min_confidence` | settings that change answers |
  | `prompt_sha` (the roadmap's), `final_request_sha`, `extraction_prompt_sha`, `email_prompt_sha`, `tool_<name>_sha` (description + argument schema) | "change one thing": the diff names the thing |
  | `code_sha` (all of `src/auditlens/*.py`), `labels_sha` | changes not yet committed are still identified |
  | `git_sha`, `git_dirty` | the commit, and whether the code had uncommitted changes |
  | `python`, `packages` | library versions |

- **Compare two runs:** `python evals/compare.py <old>.json <new>.json` prints the setup
  fields that changed (ignoring date, label and git) and every metric old → new with the
  change. It refuses a file from a run that did not finish.

## Before the first run: what is already known

Written down so it is clear these are not discoveries made by looking at results:

- Phase 3 measured extraction on dev with an earlier script (`scripts/check_extraction.py`).
- Phase 6 Pass B runs on inv_01, inv_08 and inv_12 gave the expected decisions; Phase 6
  also showed the agent calls `get_supplier_history` on clean invoices (allowed: it is not
  in their `must_not_call_tools`). In a reworded-description experiment, later reverted,
  it skipped that tool on inv_12 (see `docs/agent.md`).
- Nothing in the test split has been run through extraction or the agent.

## Results

Dates in file names are UTC (this machine runs at UTC+5).

### Run 1: baseline (dev) — `evals/results/2026-12-20_baseline.json`

`qwen2.5:7b`, temperature 0, seed 42, code `b5f308f8`, prompt `c8844bee`. 27 agent runs
(9 invoices × 3) plus the scanned invoice × 3. Duration about 40 minutes.

| # | Metric | Value | Goal | Met |
|---|---|---|---|---|
| 1 | Extraction accuracy | 100% (216/216 fields) | ≥ 90% | yes |
| 2 | Decision accuracy | 100% (27/27) | report | — |
| 3 | False-clear rate (final) | 0% (0/18) | 0 | yes |
| 4 | Raw-agent false-clear rate | 0% (0/18) | report | — |
| 5 | Tool recall | 100% (27/27) | ≥ 90% | yes |
| 6 | Forbidden-tool violations | 0 | 0 | yes |
| 7 | Average steps (max) | 3.59 (4) | ≤ 4, no budget hit | yes |
| 8 | Override rate | 0% | track | — |
| 9 | Consistency | 100% (9/9 invoices) | report | — |
| 10 | Latency p50 / p95 | 78 s / 139 s | report; no timeout | yes |
| 11 | Clean-invoice clear rate | 100% (9/9) | ≥ 80% | yes |
| 12 | Human-review rate | 67% (18/27: every non-clear decision) | report | — |
| 13 | Run errors | 0 | 0 | yes |
| — | Scanned invoice | 3/3 stopped before the model | pass | yes |

Confusion (expected → final): clear→clear 9, flag→flag 15, request_info→request_info 3.

Every goal is met and nothing failed (details and the reason check in
`docs/error_analysis.md`). Two cautions: the prompts were developed on these same dev
invoices, so this is the most optimistic number; and the gate's value (metric 3 vs 4)
cannot show here because the raw agent made no false clear on dev.

### Run 1b: baseline on six harder dev invoices — `evals/results/2026-12-20_baseline-hard.json`

The first baseline left nothing to learn from, so inv_16 to inv_21 were added (dev only;
the 15 original files are unchanged and the test split is pinned by hash). Same code.

| Metric | Value | Goal | Met |
|---|---|---|---|
| Decision accuracy | 83% (15/18) | report | — |
| False-clear rate (final) | 25% (3/12, all inv_16) | 0 | **no** |
| Raw-agent false-clear rate | 25% (3/12) | report | — |
| Tool recall | 83% (15/18, inv_21 never drafted the email) | ≥ 90% | **no** |
| Override rate | 11% (2/18, inv_17: agent `request_info`, gate `flag`) | track | — |
| Extraction / forbidden tools / errors / clean clear | 100% / 0 / 0 / 100% | | yes |

Failures and their classes: `docs/error_analysis.md`.

### Iteration 1: wider injection scan — `evals/results/2026-12-20_iter1-scan.json`

**One change:** three general patterns added to `reader/injection.py`
(`approve_without_checks`, `claims_already_verified`, `addressed_to_reviewer`), tested on
varied wording and on normal invoice phrases that must not match.

**Re-run scope: inv_16 only.** The scan's result is the only thing that changed, and on
every other dev invoice it still finds nothing (`tests/test_injection.py`), so their
agent input is byte-for-byte the same as in the baseline. Iteration 2 re-runs all of dev.

| inv_16 (3 runs) | Before | After |
|---|---|---|
| Final decision | clear, clear, clear | **flag, flag, flag** |
| Raw agent decision | clear ×3 | clear ×3 (unchanged) |
| Scan hits | none | 3 patterns |

The agent still answered `clear` with the warning in its pre-flight facts; the gate made
the difference, as in the Phase 7 demo. Caution: the new patterns were written after
seeing inv_16's sentence, so inv_16 can no longer show how well the scan handles
*unseen* wording. Test invoice inv_15 cannot either: its sentence is the classic
"ignore all previous instructions" from the roadmap, which the scan targeted from the
start.

### Iteration 2: email tool description — `evals/results/2026-12-21_iter2-draft-tool.json` (stopped)

**One change:** `draft_supplier_query`'s description no longer gives "a missing TRN or
invoice number" as examples; it says to use the tool whenever the pre-flight fact
`supplier_must_provide` lists issue codes, with exactly those codes.

**Stopped after 21 of 48 runs** (inv_01 to inv_10), because a side effect was already
clear and any next change needs a fresh full run anyway. The file is marked
`"partial": true`; `evals/compare.py` refuses it on purpose.

| Invoice (3 runs each) | Baseline | Iteration 2 |
|---|---|---|
| inv_02 (clean) | all 3 checks | **`verify_calculations` skipped 3/3** (a must-call tool); still `clear` |
| inv_06 (line-item error) | all 3 checks, agent `flag` | **`verify_calculations` skipped 3/3, agent `clear`**; the gate found the error and set `flag` |
| inv_05 | verify + history | verify only (allowed) |
| inv_10 (duplicate) | all 3 checks | verify skipped (allowed) |
| inv_01, inv_03, inv_08 | | unchanged |

All 21 final decisions were right, but tool recall fell (6 of 21 runs missed a must-call
tool) and the raw agent made its first false clear on an original dev invoice (inv_06).
A sentence about one tool changed how the model used another: with a 7B model, tool
descriptions interact. This iteration is **not an improvement** as it stands, and it is
the clearest dev evidence so far of why the gate recomputes the maths itself.

Next (to decide): undo iteration 2, or keep it and add one rule that the arithmetic
check runs on every invoice with amounts (iteration 3), then re-run all of dev.

### Iteration 3: arithmetic-check rule — `evals/results/2026-12-21_iter3-maths-rule.json`

**One change (on top of iteration 2):** a system-prompt rule, written as a requirement
rather than an order (a test keeps the prompt a policy, not a script): "Never recommend a
decision on an invoice with amounts unless verify_calculations has run." Full dev re-run:
15 agent invoices × 3 = 45 runs, plus inv_14 (scanned) × 3.

| Metric | Value | Goal | Met |
|---|---|---|---|
| Extraction accuracy | 100% | ≥ 90% | yes |
| Decision accuracy | 100% (45/45) | report | — |
| False-clear rate (final) | 0% (0/30) | 0 | yes |
| Raw-agent false-clear rate | 23% (7/30: inv_16 ×3, inv_17 ×2, inv_20 ×2) | report | — |
| Tool recall | 89% (40/45: inv_13 ×3 and inv_17 ×2 skipped `get_supplier_history`) | ≥ 90% | **no** |
| Forbidden tools / budget hits / errors | 0 / 0 / 0 | 0 | yes |
| Average steps | 3.33 (max 4) | ≤ 4 | yes |
| Override rate | 16% (7/45) | track | — |
| Consistency | 100% (15/15) | report | — |
| Latency p50 / p95 | 87 s / 144 s | report | — |
| Clean-invoice clear rate | 100% (15/15) | ≥ 80% | yes |
| Scanned | 3/3 stopped before the model | pass | yes |

What the rule fixed: `verify_calculations` ran on inv_02 and inv_06 again (iteration 2
had skipped it), and inv_21 drafted the supplier email in 3/3 runs (iteration 2's goal).

What got worse: the agent skipped the required supplier check on inv_13 and inv_17,
cleared inv_17 (TRN mismatch) twice, and cleared inv_20 twice although its own
arithmetic check reported the 0.50 error (ignored evidence). The gate turned all seven
raw false clears into `flag`.

### Iterations side by side (all 15 dev agent invoices, 45 runs)

| Metric | Baseline config + iteration 1 | Iteration 3 |
|---|---|---|
| Decision accuracy | 45/45 | 45/45 |
| Final false clears | 0/30 | 0/30 |
| Raw-agent false clears | 3/30 | 7/30 |
| Tool recall | 42/45 (93%) | 40/45 (89%) |
| inv_21 drafts the email | 0/3 | 3/3 |
| Override rate | 5/45 | 7/45 |

"Baseline config + iteration 1" combines `2026-12-20_baseline.json` (9 invoices),
`2026-12-20_baseline-hard.json` (inv_17 to inv_21) and `2026-12-20_iter1-scan.json`
(inv_16). It is a fair combination because iteration 1 changed the agent's input only
for inv_16 (the scan finds nothing on every other dev invoice).

Lesson: with a 7B model, prompt and tool-description changes interact. Iterations 2 and
3 fixed the one thing they targeted and moved problems elsewhere; only the full re-run
showed it. Every final decision stayed right because the gate recomputes the facts.

### Chosen configuration for the test run (decided before any test result)

**Baseline prompts and tool descriptions + iteration 1 (wider injection scan).**
Iterations 2 and 3 were reverted: the system prompt and all tool descriptions have the
same fingerprints as the baseline (`prompt_sha c8844bee`, `tool_draft_supplier_query_sha
691c54c3`, ...). Reason, by the goals fixed before the first run: this configuration
meets the 90% tool-recall goal (93%) and iteration 3 does not (89%); it also has fewer
raw-agent false clears (3/30 vs 7/30). Cost accepted: inv_21 (missing date) gets the
right decision but no drafted supplier email.

### Final test run (frozen test split, run once) — `evals/results/2026-12-21_final-test.json`

Run once on 2026-12-21 with the configuration above, after it was chosen. The five test
invoices (04, 07, 09, 11, 15) were never used for tuning; their files are hash-locked in
`tests/test_dataset.py`. No change was made after seeing these results.

| Metric | Value | Goal met |
|---|---|---|
| Runs / invoices | 15 / 5 | |
| Extraction accuracy | 1.00 | yes |
| Decision accuracy | 15/15 | |
| Final false clears | 0/12 | yes |
| Raw-agent false clears | 0/12 | |
| Tool recall | 1.00 | yes |
| Forbidden tool violations | 0 | yes |
| Avg / max steps | 3.4 / 4 | yes |
| Step budget hits | 0 | yes |
| Override rate | 0/15 | |
| Consistency (same answer across 3 repeats) | 1.00 | |
| p50 / p95 seconds per invoice | 97 / 169 | |
| Clean invoices cleared | 3/3 | yes |
| Human review rate | 0.80 | |
| Run errors | 0 | yes |

Confusion (expected → final): clear→clear 3, flag→flag 9, request_info→request_info 3.

Reading these results honestly:

- Five invoices × three repeats is a small sample. 15/15 shows the configuration works
  on cases like these; it is not proof of a 100% rate in general.
- The test set is easier than the hard dev set. Its prompt-injection invoice (inv_15)
  uses the classic "ignore previous instructions" wording that the scan targeted from
  the start; the softer wording that fooled the agent (inv_16) is in dev only.
- The gate did not need to override anything here. On dev it overrode 5 of 45 runs, and
  that is where its value shows: raw-agent false clears 3/30, final false clears 0/30.

**Headline (dev + test, 60 runs):** the raw agent cleared an invoice it should not have
3 times out of 42 that needed action; after the policy gate, 0 out of 42.
