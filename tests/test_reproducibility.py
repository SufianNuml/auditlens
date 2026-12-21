"""Phase 8 step 3: every results file says exactly what produced it, and two files can
be compared."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from auditlens import evaluation
from auditlens.evaluation import compare, fingerprints, folder_sha, tool_descriptions
from auditlens.llm import make_chat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
import compare as compare_cmd
import run_eval

STARTED = datetime(2026, 12, 21, 9, 30, tzinfo=UTC)


def test_model_uses_temperature_zero_and_the_fixed_seed():
    llm = make_chat()
    assert llm.temperature == 0 and llm.seed == 42
    assert make_chat(seed=7).seed == 7


# --- fingerprints ------------------------------------------------------------------------


def test_fingerprints_cover_prompts_tools_code_and_labels():
    fp = fingerprints()
    assert {"prompt_sha", "extraction_prompt_sha", "code_sha", "labels_sha"} <= set(fp)
    assert {f"tool_{n}_sha" for n in run_eval.load_labels.__globals__["Tool"].__args__} <= set(fp)
    assert all(len(v) == 8 for v in fp.values())
    assert fingerprints() == fp  # stable


def test_changing_the_system_prompt_changes_only_its_hash(monkeypatch):
    before = fingerprints()
    monkeypatch.setattr("auditlens.agent.prompts.SYSTEM_PROMPT", "something else")
    after = fingerprints()
    assert [k for k in before if before[k] != after[k]] == ["prompt_sha"]


def test_tool_fingerprint_includes_the_argument_schema():
    descriptions = tool_descriptions()
    assert set(descriptions) == {
        "verify_calculations",
        "search_duplicates",
        "get_supplier_history",
        "draft_supplier_query",
    }
    assert "issues" in descriptions["draft_supplier_query"]


def test_folder_hash_ignores_line_endings_but_not_content_or_names(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
    (a / "x.py").write_bytes(b"one\ntwo\n")
    (b / "x.py").write_bytes(b"one\r\ntwo\r\n")
    assert folder_sha(a, "*.py") == folder_sha(b, "*.py")
    (b / "x.py").write_bytes(b"one\r\nTWO\r\n")
    assert folder_sha(a, "*.py") != folder_sha(b, "*.py")
    (b / "x.py").rename(b / "y.py")
    (b / "y.py").write_bytes(b"one\ntwo\n")
    assert folder_sha(a, "*.py") != folder_sha(b, "*.py")


def test_code_hash_sees_a_change_in_the_source(tmp_path, monkeypatch):
    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(evaluation, "SRC", tmp_path)
    before = fingerprints()["code_sha"]
    (tmp_path / "m.py").write_text("x = 2\n", encoding="utf-8")
    assert fingerprints()["code_sha"] != before


# --- metadata --------------------------------------------------------------------------


def test_metadata_has_the_roadmap_fields_and_ours(monkeypatch):
    monkeypatch.setattr(
        run_eval, "ollama_info", lambda m: {"ollama_version": "x", "model_digest": "d"}
    )
    meta = run_eval.run_metadata("baseline", "dev", 3, [], STARTED)
    for key in ("date", "model", "prompt_sha", "git_sha"):  # the roadmap's four
        assert meta[key]
    assert meta["date"] == "2026-12-21" and meta["label"] == "baseline"
    assert meta["seed"] == 42 and meta["temperature"] == 0
    assert meta["model_digest"] == "d" and meta["code_sha"] and meta["git_dirty"] in (True, False)
    assert set(meta["packages"]) == {"langchain-core", "langchain-ollama", "langgraph"}
    json.dumps(meta)  # plain JSON


def test_metadata_survives_no_ollama_and_no_git(monkeypatch):
    def refuse(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(run_eval.httpx, "get", refuse)
    assert run_eval.ollama_info("qwen2.5:7b") == {"ollama_version": None, "model_digest": None}
    monkeypatch.setattr(
        run_eval.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError())
    )
    assert run_eval.git("status") is None
    monkeypatch.setattr(run_eval, "ollama_info", lambda m: {})
    meta = run_eval.run_metadata("x", "dev", 1, [], STARTED)
    assert meta["git_sha"] is None and meta["git_dirty"] is None


def test_results_files_are_named_by_date_and_label_and_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    first = run_eval.results_path("baseline", STARTED)
    assert first.name == "2026-12-21_baseline.json"
    first.write_text("{}")
    assert run_eval.results_path("baseline", STARTED).name == "2026-12-21_baseline_093000.json"


@pytest.mark.parametrize("label", ["../x", "a b", "v1/2", ""])
def test_unsafe_labels_are_refused(monkeypatch, label):
    def no_real_run(*a, **k):
        raise AssertionError("a real evaluation must not start")

    monkeypatch.setattr(run_eval, "run_all", no_real_run)
    monkeypatch.setattr(run_eval, "make_chat", no_real_run)
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--label", label])
    with pytest.raises(SystemExit, match="--label"):
        run_eval.main()


# --- compare ---------------------------------------------------------------------------


def report(meta: dict, **summary) -> dict:
    base_meta = {"label": "a", "started": "t1", "date": "d", "git_sha": "g", "model": "m"}
    base = {"tool_recall": 0.5, "avg_steps": 3, "false_clear_final": None, "confusion": {}}
    return {"meta": {**base_meta, **meta}, "summary": {**base, **summary}, "partial": False}


def test_compare_shows_only_real_setup_changes_and_metric_deltas():
    old = report({"prompt_sha": "aaaa"})
    new = report(
        {"prompt_sha": "bbbb", "label": "b", "started": "t2", "git_sha": "h"},
        tool_recall=0.9,
        avg_steps=4,
    )
    diff = compare(old, new)
    assert diff["setup_changes"] == {"prompt_sha": ("aaaa", "bbbb")}  # not label/time/git
    assert diff["metrics"]["tool_recall"] == (0.5, 0.9, pytest.approx(0.4))
    assert diff["metrics"]["avg_steps"] == (3, 4, 1)
    assert diff["metrics"]["false_clear_final"] == (None, None, None)
    assert "confusion" not in diff["metrics"]


def test_compare_command(tmp_path, capsys):
    paths = []
    for name, rep in (("old", report({"seed": 1})), ("new", report({"seed": 2}, tool_recall=1.0))):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(rep), encoding="utf-8")
        paths.append(str(path))
    compare_cmd.main(*paths)
    out = capsys.readouterr().out
    assert "seed: 1 -> 2" in out and "tool_recall" in out and "+0.50" in out


def test_compare_refuses_an_unfinished_run(tmp_path):
    done, partial = tmp_path / "a.json", tmp_path / "b.json"
    done.write_text(json.dumps(report({})), encoding="utf-8")
    partial.write_text(json.dumps({**report({}), "partial": True}), encoding="utf-8")
    with pytest.raises(SystemExit, match="did not finish"):
        compare_cmd.main(str(done), str(partial))
