import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from auditlens.db.repo import connect
from auditlens.labels import load_labels
from auditlens.reader.pdf import sha256_file
from auditlens.schemas import Invoice, LineItem
from auditlens.tools import TOOL_NAMES, RunContext, build_tools

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from seed_db import seed


class FakeLLM:
    def __init__(self, reply="Could you please send your TRN?"):
        self.reply = reply

    def invoke(self, prompt):
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(content=self.reply)


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("db") / "seed.db")
    seed(path)
    conn = connect(path, read_only=True)
    yield conn
    conn.close()


def label(invoice_id: str):
    return next(
        lb for lb in load_labels(ROOT / "data" / "labels") if lb.file.startswith(invoice_id)
    )


def invoice_of(lb) -> Invoice:
    """Labels have no line items: add one that matches the printed subtotal."""
    f = lb.expected_fields
    line = LineItem(description="Item", quantity=1, unit_price=f.subtotal, line_total=f.subtotal)
    return Invoice(**f.model_dump(), line_items=[line])


def tools_for(invoice_id, conn, llm=None, ungrounded=()):
    lb = label(invoice_id)
    ctx = RunContext(
        invoice=invoice_of(lb),
        file_hash=sha256_file(str(ROOT / "data" / "invoices" / lb.file)),
        ungrounded_amounts=list(ungrounded),
    )
    return {t.name: t for t in build_tools(ctx, conn, llm or FakeLLM())}


def call(tools, name, args=None) -> dict:
    return json.loads(tools[name].invoke(args or {}))


def test_exactly_the_four_allowed_tools(seeded):
    """Adding a tool, such as one that sends email, must be a conscious decision."""
    assert (
        tuple(tools_for("inv_01", seeded))
        == TOOL_NAMES
        == (
            "verify_calculations",
            "search_duplicates",
            "get_supplier_history",
            "draft_supplier_query",
        )
    )


def test_model_can_pass_nothing_but_issue_codes(seeded):
    tools = tools_for("inv_01", seeded)
    for name in TOOL_NAMES[:3]:
        assert tools[name].tool_call_schema.model_json_schema()["properties"] == {}
    issues = tools["draft_supplier_query"].tool_call_schema.model_json_schema()
    assert set(issues["properties"]) == {"issues"}
    assert "send_payment" not in json.dumps(issues)


def test_every_tool_has_a_description_that_says_when_to_use_it(seeded):
    for tool in tools_for("inv_01", seeded).values():
        assert "Use it" in tool.description, tool.name


def test_clean_invoice(seeded):
    tools = tools_for("inv_01", seeded)
    calc = call(tools, "verify_calculations")
    assert calc["ok"] and calc["data"]["passed"]
    assert calc["summary"] == "No calculation issues found."
    assert call(tools, "search_duplicates")["data"]["matches"] == []
    history = call(tools, "get_supplier_history")
    assert history["summary"].startswith("Known supplier (Gulf Tech Trading LLC)")


def test_calculation_error_is_reported(seeded):
    calc = call(tools_for("inv_05", seeded), "verify_calculations")
    assert calc["ok"]
    assert not calc["data"]["passed"]
    assert calc["summary"] == "1 calculation issue(s) found."
    assert "should be 90.00" in calc["data"]["issues"][0]


def test_ungrounded_amounts_are_passed_on(seeded):
    calc = call(tools_for("inv_01", seeded, ungrounded=["total"]), "verify_calculations")
    assert calc["data"]["ungrounded_amounts"] == ["total"]
    assert "Not found in the PDF text: total" in calc["summary"]


@pytest.mark.parametrize(
    ("invoice_id", "reason"), [("inv_10", "same_file"), ("inv_11", "same_supplier_and_number")]
)
def test_duplicates_are_reported(seeded, invoice_id, reason):
    result = call(tools_for(invoice_id, seeded), "search_duplicates")
    assert result["data"]["matches"][0]["reason"] == reason
    assert result["summary"].startswith("1 possible duplicate(s).")


def test_new_supplier_is_reported(seeded):
    result = call(tools_for("inv_12", seeded), "get_supplier_history")
    assert result["ok"] and result["data"]["is_new_supplier"]
    assert result["summary"] == "New supplier: no earlier invoices on record."


def test_missing_trn_draft(seeded):
    result = call(tools_for("inv_08", seeded), "draft_supplier_query", {"issues": ["missing_trn"]})
    assert result["ok"] and not result["data"]["used_template"]
    assert "Could you please send your TRN?" in result["data"]["draft"]


def test_draft_falls_back_to_the_template(seeded):
    tools = tools_for("inv_08", seeded, llm=FakeLLM(ConnectionError("down")))
    result = call(tools, "draft_supplier_query", {"issues": ["missing_trn"]})
    assert result["ok"] and result["data"]["used_template"]
    assert "(fixed template; the AI draft failed)" in result["summary"]


@pytest.mark.parametrize("args", [{}, {"issues": ["send_payment"]}, {"issues": "missing_trn"}])
def test_invalid_issue_codes_come_back_as_a_result(seeded, args):
    result = call(tools_for("inv_08", seeded), "draft_supplier_query", args)
    assert not result["ok"]
    assert "missing_trn" in result["error"]


def test_empty_issue_list_comes_back_as_a_result(seeded):
    result = call(tools_for("inv_08", seeded), "draft_supplier_query", {"issues": []})
    assert not result["ok"]
    assert result["error"].startswith("ValueError")


def test_invalid_codes_in_a_model_tool_call_become_a_tool_message(seeded):
    tool = tools_for("inv_08", seeded)["draft_supplier_query"]
    message = tool.invoke(
        {"type": "tool_call", "id": "call_1", "name": tool.name, "args": {"issues": ["x"]}}
    )
    assert message.tool_call_id == "call_1"
    assert json.loads(message.content)["ok"] is False


def test_database_failure_becomes_ok_false(tmp_path):
    path = tmp_path / "t.db"
    sqlite3.connect(path).close()  # a database without tables
    conn = connect(str(path), read_only=True)
    tools = tools_for("inv_01", conn)
    for name in ("search_duplicates", "get_supplier_history"):
        result = call(tools, name)
        assert not result["ok"]
        assert result["error"].startswith("OperationalError: no such table")
    conn.close()


def test_checks_that_could_not_run_are_in_the_summary(seeded):
    tools = tools_for("inv_09", seeded)  # no invoice number
    assert (
        "Not checked, values missing: same_supplier_and_number."
        in call(tools, "search_duplicates")["summary"]
    )
    ctx = RunContext(invoice=Invoice(total=1), file_hash="x", ungrounded_amounts=[])
    calc = json.loads(build_tools(ctx, seeded, FakeLLM())[0].invoke({}))
    assert "Not checked, values missing: line_items, subtotal" in calc["summary"]


@pytest.mark.parametrize(
    ("name", "trn", "warning"),
    [
        ("Gulf Tech Trading LLC", "999999999999999", "WARNING: the TRN differs"),
        ("Gulf Tek Trading", "100123456700003", "Recognised by TRN only"),
    ],
)
def test_supplier_warnings_are_in_the_summary(seeded, name, trn, warning):
    ctx = RunContext(
        invoice=Invoice(supplier_name=name, supplier_trn=trn), file_hash="x", ungrounded_amounts=[]
    )
    tools = {t.name: t for t in build_tools(ctx, seeded, FakeLLM())}
    assert warning in call(tools, "get_supplier_history")["summary"]


@pytest.mark.parametrize("fields", [{"ok": False}, {"ok": True, "error": "boom"}])
def test_tool_result_error_only_when_failed(fields):
    from auditlens.tools.result import ToolResult

    with pytest.raises(ValueError):
        ToolResult(summary="x", **fields)
