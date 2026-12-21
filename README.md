# auditlens
AI agent that investigates supplier invoices

## Evaluation headline

Local model `qwen2.5:7b`, every invoice run 3 times, temperature 0, fixed seed.

| | Dev (15 invoices, 45 runs) | Frozen test (5 invoices, 15 runs) |
|---|---|---|
| Decision accuracy | 45/45 | 15/15 |
| False clears by the raw agent | 3/30 | 0/12 |
| False clears after the policy gate | **0/30** | **0/12** |
| Tool recall | 93% | 100% |

The policy gate recomputes the facts (arithmetic, duplicates, supplier, injection scan)
and never lets an invoice with a problem be cleared, even when the model says "clear".
Details, iterations and limits: [docs/evaluation.md](docs/evaluation.md).
