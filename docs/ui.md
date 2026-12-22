# The app (Phase 10)

A Streamlit app for the person who checks supplier invoices. It runs on this machine
only: `streamlit run app/main.py`, opened at http://localhost:8501.

## Pages

Streamlit's multipage layout: `app/main.py` (the start page) and one file per page in
`app/pages/`. The number in a file name sets its place in the sidebar.

| Page | File | For | Shows | Backend it uses |
|---|---|---|---|---|
| Home | `app/main.py` | Everyone | What the app does, how many runs wait for review, whether the model is reachable | `list_runs`, Ollama `/api/tags` |
| Investigate | `pages/1_Investigate.py` | The person checking an invoice | Upload a PDF, watch each step live, then the report | `save_upload`, `Pipeline.run` (streamed), `audit_record` |
| Review Queue | `pages/2_Review_Queue.py` | The reviewer | Runs waiting for a person, flagged first, oldest first; the report of each; four decision buttons | `list_runs("awaiting_review")`, `Pipeline.resume` |
| History | `pages/3_History.py` | Audit, curious users | All runs and stored invoices; open any run to see its full audit record and trace | `list_runs`, `audit_record` |
| Evaluation | `pages/4_Evaluation.py` | Whoever reads the portfolio | The latest `evals/results/*.json`: the metric table and the raw vs final false clears | `evals/results/` files (read only) |

## The Investigate page (Step 3)

Code: `app/pages/1_Investigate.py`, logic in `src/auditlens/ui/investigate.py` (testable
without Streamlit), step lines in `src/auditlens/ui/steps.py`.

1. Size and `%PDF-` checks on the uploaded bytes: a refused file is never saved and no
   run is created.
2. Same file seen before? The SHA-256 of the bytes is looked up in `agent_runs`. If an
   earlier run of this exact file is `completed` or `awaiting_review`, the page stops
   here (before any model call) and links to that run. A run that ended in `error` does
   not count: the file can be tried again.
3. The file is saved as `<UPLOAD_DIR>/<uuid>.pdf` and `Pipeline.run` starts. The status
   box shows the stage (reading, extracting, investigating), then one line per agent
   step as it happens, through `on_stage` and `on_entry`.
4. Only the **Investigate** button starts a run. The uploader keeps its file across
   reruns, so without the button every click on the page would investigate again (a
   test clicks around after a run and checks there is still one run).

## The report panel (Investigate, Review Queue and History)

One shared component, so a run looks the same everywhere:

1. Recommendation badge: clear / flag / request info, with the agent's confidence.
2. Policy gate notice in a warning box when the gate changed the agent's decision, for
   example "Agent said clear; the policy gate changed it to flag: calculation issues
   found". This is the safety design working, not a flaw to hide.
3. Why a person must look (`human_reasons`), when there are any.
4. Extracted fields in a table, with pre-flight warnings (missing fields, amounts not
   printed in the PDF text).
5. Checks as green/red rows: calculations, duplicates, supplier history, required
   fields.
6. The agent's reasons and the evidence it cited.
7. Tool trace in an expander: every call, its arguments and the result summary.
8. Draft supplier email in an editable text box with a copy button. There is no Send
   button: AuditLens never sends anything.

Code: `src/auditlens/ui/report.py` (`render_report(audit_record(...), key=...)`).

The green/red check rows are the facts the **policy gate** recomputed, recorded with the
run at decision time (`agent_runs.overrides_json["checks"]`, with the pre-flight facts in
`["preflight"]`). They are not recomputed when the report is opened: after an invoice is
stored, a fresh duplicate search would find the invoice itself and show a false red row.
Runs from before Phase 10 have no recorded checks; the panel says so.

| Check | Fail (red) | Warn (amber) | Pass (green) |
|---|---|---|---|
| Calculations | an issue found | a total could not be checked (field missing) | all totals add up |
| Duplicates | possible duplicate | some duplicate rules could not run | no earlier copy |
| Required fields | a mandatory field missing or invalid | no line items | all present |
| Supplier history | the TRN differs from the record | new supplier, or recognised by TRN only | known supplier |
| Instructions in the document | prompt-injection patterns found | | none found |

## Review Queue, History and Evaluation (Step 5)

**Review Queue** (`ui/review_queue.py`): runs with status `awaiting_review`, flagged
first, then oldest first. The reviewer types a name once (kept in `st.session_state`, so
it survives visiting other pages). Each run has its full report in an expander, a reason
box and four buttons, keyed by run id. The buttons stay disabled until a name is typed;
the two override buttons also until a reason is typed. The backend enforces the same
rules again (`ReviewDecision`, then a CHECK in `review_log`). A click resumes the graph
(`Pipeline.resume`), shows what was recorded and stored, and the run leaves the queue.

**History** (`ui/history.py`): every run, newest first, and the stored invoices (the
agent's memory: "AuditLens" if a completed run stored it, else "earlier records"). Open
any run for its report and its full trace. `?run=<id>` opens one run directly (the
Investigate page links here for a duplicate file).

**Evaluation** (`ui/evaluation.py`): reads `evals/results/*.json`, never runs anything
(an evaluation takes over an hour). The frozen test split opens first. Headline: false
clears by the agent alone vs after the policy gate, counted from the rows, without the
scanned PDFs (they never reach the agent), as in `docs/evaluation.md`. Runs that were
stopped early are marked.

## State and caching

Streamlit runs the whole page again on every click.

| Kept in | What |
|---|---|
| `@st.cache_resource` (once per app process) | the checkpointer, the model client, the database path. Opened once, never on every click |
| `st.session_state` | the current run id, the reviewer's name |
| a fresh connection per action | database reads and writes. A SQLite connection is cheap; sharing one across Streamlit's threads is not safe |

Every widget gets a unique `key`, especially buttons inside loops (one set of decision
buttons per run in the queue).

Code: `src/auditlens/ui/services.py`. `get_services()` is the cached entry point;
`build_services()` is the same without Streamlit, for tests. Relative paths in the
settings are taken from the project folder, so starting `streamlit` from another folder
does not create a second, empty database. The model check on the start page is cached
for 15 seconds (`st.cache_data`), not repeated on every click. A test clicks a button
several times and checks the checkpointer was opened exactly once.

## Failure states (Step 6, `tests/test_failures.py`)

The messages live in `src/auditlens/ui/failures.py`, so they are tested without the
page. Each failure has a title, the detail, the fix (shown as a command to copy) and
whether trying again can help.

| Situation | What the user sees | Try again |
|---|---|---|
| Scanned PDF | "No readable text found. OCR is not supported in v1." The agent does not run | no |
| Refused upload (empty, too large, not a PDF) | "File refused:" and the plain reason. No run, no saved file | no |
| Too many pages, password protected | "File refused: too many pages (6; at most 5)" / "the PDF is password protected". The PDF reader finds these, so the run is kept with the reason | no |
| Ollama not reachable | "The local model is not running." and `ollama serve` | yes |
| Model not installed | "The model qwen2.5:7b is not installed." and `ollama pull qwen2.5:7b` | yes |
| Model too slow | The time limit (`LLM_TIMEOUT_S`) and that a second try often works | yes |
| Extraction failed after retries | "The model could not read the invoice fields, even after retries." and the last problem | yes |
| Any other error | The error as stored | yes |
| Same file uploaded again | A link to the earlier run and its result, before any model call | — |
| An override without a reason | The button stays disabled; the backend refuses it too | — |

**Try again** investigates the file already saved in `data/uploads/` as a new run, with
the same live steps. The failed run stays in the History with its trace, so nothing is
lost or overwritten. A retry is not offered where the same file would fail the same way.

The footer of every page shows the model name and the app version: it helps when
results differ between machines.

## Settings (`.streamlit/config.toml`)

| Setting | Value | Why |
|---|---|---|
| `server.address` | `localhost` | Only this machine can open the app, not the local network |
| `server.maxUploadSize` | `10` (MB) | Matches `MAX_UPLOAD_MB`: a huge file is refused before it is held in memory. A test keeps the two equal |
| `browser.gatherUsageStats` | `false` | Streamlit sends usage statistics by default. AuditLens sends nothing anywhere |
| `client.toolbarMode` | `minimal` | No developer menu for the end user |

## Limits (v1)

- Reviewers type their name; there is no login (see the README).
- One person at a time: the app is meant for one machine, not a shared server.
- The live steps of a run are not in the screenshots: they show only while a run is going.

## Screenshots

Taken from the running app on a scratch database with one synthetic invoice
(inv_12, waiting for review): [start page](screenshots/home.png),
[Investigate](screenshots/investigate.png), [Review Queue](screenshots/review-queue.png),
[History](screenshots/history.png), [Evaluation](screenshots/evaluation.png).
