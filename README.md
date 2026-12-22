# auditlens

[![CI](https://github.com/SufianNuml/auditlens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SufianNuml/auditlens/actions/workflows/ci.yml)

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

## Human review and audit trail

Invoices that need a person wait in a review queue. The reviewer approves the
recommendation or overrides it (an override needs a written reason). Every investigation
keeps the model name, the full tool trace, the agent's raw decision, the policy gate's
final decision and overrides, and the reviewer's decision with a timestamp. The review
log is append-only. Details: [docs/agent.md](docs/agent.md).

## Limitations

- **Reviewers are not authenticated.** In v1 a reviewer is identified by a typed name.
  Anyone who can open the app can review under any name. Real login and role-based access
  are planned for v2.
- **Small evaluation set.** 21 synthetic invoices (16 dev, 5 frozen test). See
  [docs/evaluation.md](docs/evaluation.md).
