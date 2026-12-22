# Tests

Every test except two runs **without a model**: no Ollama, no GPU, no network, no
`.env`, and no file in `data/` is written. That is what lets them run in CI.

```bash
pytest -m "not llm"                         # what CI runs (about 800 tests, 1-2 minutes)
pytest -m "not llm" --cov=auditlens         # with coverage
pytest -m llm                               # the 2 real-model tests: needs Ollama running
```

## How the model is replaced

The real reader, database, tools, policy gate and checkpoints are used everywhere. Only
the model is scripted:

| Test double | Where | What it plays |
|---|---|---|
| `FakeChat` | `agent_fakes.py` | The agent: replays scripted replies (tool calls, then a final recommendation). The roadmap's `ScriptedLLM` |
| `asks(call("verify_calculations"))` | `agent_fakes.py` | One scripted agent turn that calls a tool |
| `raw_answer(...)` | `agent_fakes.py` | An extraction answer in the raw form the real model returns, invalid JSON included |
| `PipelineLLM` | `test_pipeline.py` | The extraction and then the agent, for a whole pipeline run |
| `ScriptedOllama` | `test_failure_scenarios.py` | A real `ChatOllama` whose HTTP answers are scripted, so LangChain's own parsing runs |
| `flagged_llm()` | `test_resume.py` | A run that ends waiting for a reviewer |

The Phase 11 failure scenarios (`docs/failure_scenarios.md`) are scripted the same way:
garbage output, a model that goes down, a tool that fails, an agent that loops, an
injected invoice, a duplicate upload, and a process killed in the middle of a review
(`crash_helper.py`, `restart_helper.py`).

## Fixtures and rules

- Databases are seeded into `tmp_path` (`seeded_db_path` in `conftest.py`); tests never
  open `data/auditlens.db` or create `data/checkpoints.db` or `data/uploads`.
- A test that needs the real model is marked `@pytest.mark.llm` and is excluded from CI.
- The five test-split invoices (04, 07, 09, 11, 15) are hash-locked in `test_dataset.py`.

## Checks on every commit

`pre-commit` runs three checks before each `git commit` (`.pre-commit-config.yaml`):

| Hook | Blocks a commit that |
|---|---|
| ruff | breaks a lint rule |
| black | is not formatted (it fixes the file: add it again and commit) |
| gitleaks | contains a secret: an API key, a token, a private key |

```bash
pip install -r requirements.txt && pre-commit install    # once per clone
pre-commit run --all-files                              # by hand
```

ruff and black are pinned to the versions in `requirements.lock`, so the hook and CI
agree. CI runs the same checks again, so `git commit --no-verify` saves nothing.
