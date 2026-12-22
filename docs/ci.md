# CI/CD and how changes reach `main` (Phase 12)

Three layers, each catching what the one before can miss:

| Layer | Runs | Checks | Set up in |
|---|---|---|---|
| Pre-commit hooks | on your machine, at every `git commit` | ruff, black, gitleaks on the staged files; the commit message format | `.pre-commit-config.yaml` |
| CI | on GitHub, at every push and pull request to `main` | lint, format, ~800 tests with coverage ≥ 95%, gitleaks on the whole history | `.github/workflows/ci.yml` |
| Branch protection | on GitHub, at merge | `main` only takes a pull request whose CI checks passed | repository settings (below) |

CI needs **no secrets**: nothing in it calls a model or a cloud service. The tests replace
the model with scripted answers (`tests/README.md`); the 2 tests that need a real Ollama
model are marked `llm` and left out. The evaluation is not in CI either: it needs the model,
takes hours and varies a little between runs. CI guards the code; the evaluation guards the
agent's behaviour and is run before a release (`docs/evaluation.md`).

## The CI jobs

| Job (name shown on GitHub) | What fails it |
|---|---|
| `Lint and format` | a ruff rule, or a file black would change, in `src tests scripts evals app`; a public class or function in `src/` or `app/` without a docstring |
| `Tests (no real model)` | any failing test, or coverage below 95% (it is about 99%). A test that tries to reach a model fails at once: `OLLAMA_BASE_URL` points at a port where nothing listens |
| `Secret scan (gitleaks)` | a key, token or password anywhere in the git history |

Packages are installed from `requirements.lock`, the exact versions used on the
development machine, with Python 3.12. The jobs only read the repository
(`permissions: contents: read`).

Made CI-ready in Phase 12, found by running the suite on Linux before the first push:
Faker draws random dates differently on Windows and Linux, so CI rebuilt other invoices
than the committed ones and the frozen test split check failed. The generator now uses one
draw on every system (`random_date` in `scripts/generate_invoices.py`) and rebuilds all 46
data files byte for byte on both.

## How a change reaches `main`

```bash
git switch -c feat/short-name          # 1. a branch per change
# ... work; the hooks check every commit ...
git commit -m "feat: what changed"     # 2. type: summary (feat, fix, test, docs, ci, chore, ...)
git push -u origin feat/short-name     # 3. push the branch
```

4. On GitHub, open a pull request into `main`. The template asks how the change was checked.
5. CI runs on the pull request. Merge only when the three checks are green.

Commit types: `feat` new behaviour, `fix` a bug, `test` tests only, `docs`, `ci` the
pipeline, `chore` upkeep, `refactor`, `perf`, `build`, `style`, `revert`. A `!` marks a
breaking change (`feat!: ...`). The commit-msg hook refuses anything else.

## Branch protection (repository settings, set once)

The CI checks can be required only after they have run once on GitHub, so this is set
after the first pull request's CI run.

**Settings → Rules → Rulesets → New ruleset → New branch ruleset**

| Setting | Value | Why |
|---|---|---|
| Ruleset name | `protect main` | |
| Enforcement status | Active | |
| Bypass list | empty | the rules apply to the owner too |
| Target branches | Include default branch | `main` |
| Restrict deletions | on | `main` cannot be deleted |
| Block force pushes | on | history cannot be rewritten |
| Require a pull request before merging | on, required approvals **0** | every change goes through a pull request; a solo owner cannot approve their own |
| Require status checks to pass | on, with "require branches to be up to date"; add `Lint and format`, `Tests (no real model)`, `Secret scan (gitleaks)` | a red check blocks the merge |

With this in place a direct `git push` to `main` is refused, and the merge button stays
disabled until CI is green.
