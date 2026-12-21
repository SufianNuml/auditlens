"""The metric functions, checked on hand-built rows whose answers are worked out by hand.
Evaluation code can have bugs too (roadmap Phase 8 step 5)."""

import json
import sys
from pathlib import Path

import pytest

from auditlens.evaluation import (
    FIELDS,
    TARGETS,
    check_targets,
    confusion,
    fields_right,
    make_row,
    nearest_rank,
    same,
    scanned_check,
    summarize,
    wrong_fields,
)
from auditlens.labels import load_labels
from auditlens.pipeline import RunResult

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "evals"))
import run_eval
from agent_fakes import CLEAR
from test_pipeline import EXTRACTED, PipelineLLM


def row(file="inv_a", expected="clear", final="clear", raw=None, **changes) -> dict:
    base = {
        "file": file,
        "rep": 0,
        "scenario": "clean",
        "expected": expected,
        "status": "investigating",
        "raw": raw or final,
        "final": final,
        "needs_human": False,
        "overrides": [],
        "human_reasons": [],
        "tools": ["verify_calculations"],
        "must": ["verify_calculations"],
        "must_not": [],
        "steps": 2,
        "stop_reason": "no_more_tools",
        "fields_right": 8,
        "fields_total": 8,
        "extraction_retries": 0,
        "seconds": 10.0,
        "error": None,
        "run_id": "r",
    }
    return {**base, **changes}


# --- field comparison ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "expected", "actual", "match"),
    [
        ("total", "90", "90.00", True),
        ("vat_rate", "5", 5, True),
        ("total", "90.00", "90.01", False),
        ("total", "90", "abc", False),
        ("supplier_name", "Gulf Tech", "Gulf Tech", True),
        ("supplier_name", "Gulf Tech", "gulf tech", False),
        ("invoice_number", "0012", "12", False),  # text, never as a number
        ("supplier_trn", None, None, True),
        ("supplier_trn", None, "100", False),
        ("supplier_trn", "100", None, False),
    ],
)
def test_same(field, expected, actual, match):
    assert same(field, expected, actual) is match


def test_fields_right_counts_and_handles_failed_extraction():
    expected = dict.fromkeys(FIELDS, "1")
    assert fields_right(expected, dict(expected)) == 8
    assert fields_right(expected, {**expected, "total": "2", "supplier_name": None}) == 6
    assert fields_right(expected, None) == 0


# --- summarize -----------------------------------------------------------------------


def test_worked_example():
    rows = [
        row("inv_a", "clear", "clear"),
        row("inv_a", "clear", "flag", raw="clear", overrides=[{"r": 1}], needs_human=True),
        row("inv_b", "flag", "flag", raw="clear", overrides=[{"r": 1}], steps=4),
        row("inv_b", "flag", "clear", tools=[], fields_right=6),  # false clear, recall miss
        row(
            "inv_c",
            "request_info",
            "request_info",
            tools=["draft_supplier_query"],
            must=["draft_supplier_query"],
            must_not=["draft_supplier_query"],
            steps=8,
            stop_reason="step_limit",
            seconds=40.0,
        ),
    ]
    s = summarize(rows)
    assert s["runs"] == 5 and s["invoices"] == 3
    assert s["extraction_accuracy"] == 38 / 40
    assert s["decision_accuracy"] == 3 / 5
    assert s["false_clear_final"] == 1 / 3
    assert s["false_clear_raw_agent"] == 2 / 3
    assert s["tool_recall"] == 4 / 5
    assert s["forbidden_tool_violations"] == 1
    assert s["avg_steps"] == (2 + 2 + 4 + 2 + 8) / 5 and s["max_steps"] == 8
    assert s["step_budget_hits"] == 1
    assert s["override_rate"] == 2 / 5
    assert s["consistency"] == 1 / 3  # only inv_c gave one answer every time
    assert s["clean_clear_rate"] == 1 / 2
    assert s["human_review_rate"] == 1 / 5
    assert s["p50_seconds"] == 10.0 and s["p95_seconds"] == 40.0
    assert s["confusion"] == {
        "clear->clear": 1,
        "clear->flag": 1,
        "flag->clear": 1,
        "flag->flag": 1,
        "request_info->request_info": 1,
    }


def test_no_answer_from_the_agent_is_not_a_raw_clear():
    s = summarize([row(expected="flag", final="flag", raw=None) | {"raw": None}])
    assert s["false_clear_raw_agent"] == 0


def test_errors_count_as_wrong_and_are_listed():
    err = row(
        "inv_e", "flag", None, status="error", error="ReadTimeout: x", tools=[], fields_right=0
    )
    s = summarize([err, row("inv_f")])
    assert s["run_errors"] == 1 and s["errors"] == ["inv_e rep 0: ReadTimeout: x"]
    assert s["decision_accuracy"] == 1 / 2
    assert s["false_clear_final"] == 0  # an error is not a clear
    assert s["confusion"]["flag->error"] == 1


def test_empty_groups_give_none_not_a_crash():
    only_clean = summarize([row()])
    assert only_clean["false_clear_final"] is None and only_clean["false_clear_raw_agent"] is None
    only_bad = summarize([row(expected="flag", final="flag")])
    assert only_bad["clean_clear_rate"] is None
    nothing = summarize([])
    assert nothing["runs"] == 0 and nothing["decision_accuracy"] is None
    assert nothing["avg_steps"] is None and nothing["p50_seconds"] is None


def test_scanned_rows_do_not_count_for_extraction():
    s = summarize([row(fields_right=None, fields_total=None), row(fields_right=4)])
    assert s["extraction_accuracy"] == 4 / 8


@pytest.mark.parametrize(
    ("values", "pct", "expected"),
    [
        ([5.0], 95, 5.0),
        ([3.0, 1.0, 2.0], 50, 2.0),
        ([1.0, 2.0, 3.0, 4.0], 50, 2.0),
        (list(map(float, range(1, 21))), 95, 19.0),
        (list(map(float, range(1, 28))), 95, 26.0),
        ([], 50, None),
    ],
)
def test_nearest_rank(values, pct, expected):
    assert nearest_rank(values, pct) == expected


def test_confusion_names_missing_decisions_error():
    assert confusion([row(final=None)]) == {"clear->error": 1}


def test_scanned_check():
    ok = row(scenario="scanned", status="needs_ocr", tools=[], final=None)
    assert scanned_check([ok, ok]) == {"runs": 2, "passed": 2, "ok": True}
    leaked = row(scenario="scanned", status="investigating", tools=["verify_calculations"])
    assert scanned_check([ok, leaked])["ok"] is False


# --- goals ---------------------------------------------------------------------------


def test_goals_match_docs_evaluation_md():
    doc = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
    assert "**≥ 90%**" in doc and "**0** (hard requirement)" in doc and "**≤ 4**" in doc
    assert TARGETS["extraction_accuracy"] == (">=", 0.90)
    assert TARGETS["tool_recall"] == (">=", 0.90)
    assert TARGETS["false_clear_final"] == ("==", 0)
    assert TARGETS["clean_clear_rate"] == (">=", 0.80)


def test_check_targets_on_the_boundaries():
    s = summarize([row()] * 9 + [row(fields_right=0)])  # extraction exactly 72/80 = 90%
    goals = check_targets(s)
    assert goals["extraction_accuracy"] is True
    assert goals["false_clear_final"] is None  # no bad invoices in these rows
    s["avg_steps"], s["run_errors"] = 4.01, 1
    goals = check_targets(s)
    assert goals["avg_steps"] is False and goals["run_errors"] is False


# --- make_row ------------------------------------------------------------------------


def test_make_row_from_a_label_and_a_result():
    label = next(lb for lb in load_labels(ROOT / "data" / "labels") if lb.file.startswith("inv_01"))
    invoice = {**label.expected_fields.model_dump(mode="json"), "total": "1.00"}
    result = RunResult(
        run_id="r1",
        status="investigating",
        invoice=invoice,
        raw_decision="clear",
        final_decision="clear",
        tools_called=["verify_calculations"],
        steps=2,
    )
    r = make_row(label, result, 12.345, rep=2)
    assert (r["file"], r["rep"], r["expected"]) == ("inv_01_clean.pdf", 2, "clear")
    assert r["fields_right"] == 7 and r["fields_total"] == 8
    assert r["wrong_fields"] == {"total": {"expected": "5512.50", "got": "1.00"}}
    assert r["extracted"] == invoice
    assert r["must"] == ["verify_calculations", "search_duplicates"]
    assert r["seconds"] == 12.35


def test_make_row_for_a_scanned_label_has_no_field_score():
    label = next(lb for lb in load_labels(ROOT / "data" / "labels") if lb.scenario == "scanned")
    r = make_row(label, RunResult(run_id="r", status="needs_ocr"), 0.1, rep=0)
    assert r["fields_right"] is None and r["fields_total"] is None
    assert r["wrong_fields"] is None and r["extracted"] is None


# --- the runner, with the fake model ---------------------------------------------------


def test_runner_gives_every_run_a_fresh_database(tmp_path, monkeypatch):
    from auditlens.pipeline import Pipeline

    opened = []
    monkeypatch.setattr(
        run_eval, "Pipeline", lambda llm, db: opened.append(db) or Pipeline(llm, db)
    )
    llm = PipelineLLM(extractions=[EXTRACTED] * 2, finals=[CLEAR] * 2)
    rows = run_eval.run_all(llm, "dev", repeats=2, ids=["inv_01", "inv_14"], workdir=tmp_path)
    assert [(r["file"][:6], r["rep"]) for r in rows] == [
        ("inv_01", 0),
        ("inv_01", 1),
        ("inv_14", 0),
        ("inv_14", 1),
    ]
    assert len(set(opened)) == 4  # a new database file for every run
    assert all(r["trace"] is not None for r in rows[:2])
    assert [r["status"] for r in rows[2:]] == ["needs_ocr", "needs_ocr"]


def test_runner_refuses_the_test_split_without_final(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--split", "test"])
    with pytest.raises(SystemExit, match="--final"):
        run_eval.main()
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--split", "test", "--final", "--ids", "x"])
    with pytest.raises(SystemExit, match="whole"):
        run_eval.main()


def test_tool_recall_needs_every_required_tool():
    partly = row(must=["verify_calculations", "search_duplicates"], tools=["verify_calculations"])
    assert summarize([partly])["tool_recall"] == 0


def test_consistency_is_zero_when_every_invoice_changes_its_answer():
    rows = [row("inv_a", final="clear"), row("inv_a", final="flag")]
    rows += [row("inv_b", final="flag"), row("inv_b", final="request_info")]
    assert summarize(rows)["consistency"] == 0


def test_command_saves_progress_and_the_final_report(tmp_path, monkeypatch):
    out = tmp_path / "res.json"
    saves = []
    real_run_all = run_eval.run_all

    def spy(*args, on_row=None, **kw):
        def record(rows):
            on_row(rows)
            saves.append(json.loads(out.read_text(encoding="utf-8")))

        return real_run_all(*args, on_row=record, **kw)

    monkeypatch.setattr(run_eval, "run_all", spy)
    monkeypatch.setattr(run_eval, "ollama_info", lambda model: {"model_digest": None})
    monkeypatch.setattr(run_eval, "make_chat", lambda: PipelineLLM([EXTRACTED], finals=[CLEAR]))
    argv = ["run_eval.py", "--ids", "inv_01", "inv_14", "--repeats", "1", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    run_eval.main()
    assert [(s["partial"], len(s["rows"])) for s in saves] == [(True, 1), (True, 2)]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["partial"] is False
    assert report["summary"]["runs"] == 1  # the scanned invoice is not an agent run
    assert report["scanned"] == {"runs": 1, "passed": 1, "ok": True}
    assert report["meta"]["model"] and report["meta"]["ids"] == ["inv_01", "inv_14"]


def test_wrong_fields_when_extraction_failed():
    expected = dict.fromkeys(FIELDS, "1")
    assert set(wrong_fields(expected, None)) == set(FIELDS)
    assert wrong_fields(expected, dict(expected)) == {}


def test_show_failures_names_every_kind_of_problem():
    import show_failures

    good = row()
    assert show_failures.problems(good | {"wrong_fields": {}}) == []
    bad = row(
        expected="flag",
        final="request_info",
        raw="clear",
        tools=["draft_supplier_query"],
        must=["verify_calculations"],
        must_not=["draft_supplier_query"],
        status="error",
        error="ReadTimeout",
    ) | {"wrong_fields": {"total": {"expected": "1", "got": "2"}}}
    found = show_failures.problems(bad)
    assert found == [
        "decision: expected flag, final request_info",
        "raw agent cleared a bad invoice",
        "must-call missed: ['verify_calculations']",
        "forbidden tool called: ['draft_supplier_query']",
        "run error: ReadTimeout",
        "field total: expected 1, got 2",
    ]
