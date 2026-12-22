## What and why

<!-- One or two sentences: what changes, and the reason. Link the roadmap phase or the failure scenario. -->

## How it was checked

- [ ] `pytest -m "not llm"` passes (CI runs it too)
- [ ] New behaviour has a test, and the test fails without the change
- [ ] If the agent, prompts or policy gate changed: the evaluation was re-run on the **dev** split (never tuned on the test split), results in `evals/results/`

## Safety

- [ ] The policy gate can still only make a decision stricter, never looser
- [ ] No invoice text, reviewer names or reasons in the logs
- [ ] No `.env`, database, upload or log file in the change
