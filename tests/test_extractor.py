import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage

from auditlens.reader.extractor import (
    NOT_COMPLETE,
    ExtractionFailed,
    InvalidAnswer,
    extract_invoice,
    llm_schema,
    strict_json,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_fakes import raw_answer

GOOD = {"supplier_name": "ABC Trading LLC", "invoice_date": "2026-12-15", "total": 105.5}
BAD_JSON = OutputParserException("broken json")


class FakeLLM:
    """Replays the given replies in order. An exception in the list is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def with_structured_output(self, schema, include_raw=False):
        assert include_raw  # the extractor checks the model's own text
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return raw_answer(reply)


def test_valid_answer_becomes_an_invoice():
    llm = FakeLLM(GOOD)
    inv = extract_invoice("INVOICE TEXT", llm)
    assert inv.total == Decimal("105.5")
    assert inv.invoice_date == date(2026, 12, 15)
    assert inv.supplier_trn is None
    assert len(llm.prompts) == 1
    assert "INVOICE TEXT" in llm.prompts[0]


def test_fails_twice_then_succeeds():
    llm = FakeLLM(BAD_JSON, {"total": "abc"}, GOOD)
    assert extract_invoice("text", llm).supplier_name == "ABC Trading LLC"
    assert len(llm.prompts) == 3
    # the problem is fed back to the model, in our words (not the answer itself)
    assert "(the answer was not valid JSON)" in llm.prompts[1]
    assert "(total: Input should be a valid decimal)" in llm.prompts[2]
    assert "'abc'" not in llm.prompts[2]


def test_gives_up_after_the_retry_cap():
    llm = FakeLLM(*[BAD_JSON] * 5)
    with pytest.raises(
        ExtractionFailed,
        match="no valid answer in 3 attempts; last problem: the answer was not valid JSON",
    ):
        extract_invoice("text", llm)
    assert len(llm.prompts) == 3


def test_empty_answer_is_a_failure():
    with pytest.raises(ExtractionFailed, match="no data"):
        extract_invoice("text", FakeLLM(None), max_retries=0)


def test_connection_error_is_not_retried():
    llm = FakeLLM(ConnectionError("down"), GOOD)
    with pytest.raises(ConnectionError):
        extract_invoice("text", llm)
    assert len(llm.prompts) == 1


def test_curly_braces_in_the_invoice_text_are_safe():
    llm = FakeLLM(GOOD)
    extract_invoice("ref {abc} {0}", llm)
    assert "ref {abc} {0}" in llm.prompts[0]


def test_schema_requires_every_key():
    """Optional keys made the local model skip fields: 30/72 correct instead of 72/72."""
    schema = llm_schema()
    assert set(schema["required"]) == set(schema["properties"])


def test_schema_allows_amounts_only_as_numbers():
    """When text was allowed, the model wrote the VAT rate as "5%"."""
    schema = llm_schema()
    line = schema["$defs"]["LineItem"]["properties"]
    amounts = [schema["properties"][k] for k in ("subtotal", "vat_rate", "vat_amount", "total")]
    amounts += [line[k] for k in ("quantity", "unit_price", "line_total")]
    for prop in amounts:
        types = {option["type"] for option in prop["anyOf"]}
        assert "number" in types
        assert "string" not in types


# --- strict JSON: a cut-off answer is not repaired (Phase 11, scenario 1) ---------------


def raw(text: str) -> dict:
    """What ChatOllama returns with include_raw=True. Its parser repairs cut-off JSON, so
    "parsed" can hold half an invoice; strict_json must ignore it."""
    return {"raw": AIMessage(content=text), "parsed": {"repaired": True}, "parsing_error": None}


@pytest.mark.parametrize(
    "text",
    ['{"supplier_name": "Gulf', '{"supplier_name": "Gulf Tech", "total": 50', '{"total": 5067.5,'],
    ids=["inside-a-string", "inside-a-number", "after-a-comma"],
)
def test_a_cut_off_answer_is_refused(text):
    with pytest.raises(InvalidAnswer, match="not complete"):
        strict_json(raw(text))


def test_complete_json_is_read_from_the_raw_text():
    assert strict_json(raw(' {"total": 105.5}\n')) == {"total": 105.5}


@pytest.mark.parametrize("text", ["", "   "])
def test_an_empty_answer_is_no_data(text):
    assert strict_json(raw(text)) is None


def test_json_that_is_not_an_object_is_refused():
    with pytest.raises(InvalidAnswer, match="not valid JSON"):
        strict_json(raw("[1, 2]"))


class CutOffLLM(FakeLLM):
    def invoke(self, prompt):
        self.prompts.append(prompt)
        return raw(self.replies.pop(0))


def test_a_cut_off_answer_is_retried_with_a_plain_reason():
    llm = CutOffLLM('{"supplier_name": "Gulf', '{"supplier_name": "ABC Trading LLC"}')
    assert extract_invoice("text", llm).supplier_name == "ABC Trading LLC"
    assert f"({NOT_COMPLETE})" in llm.prompts[1]
    assert "Gulf" not in llm.prompts[1]
