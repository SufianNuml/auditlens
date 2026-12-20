from datetime import date
from decimal import Decimal

import pytest
from langchain_core.exceptions import OutputParserException

from auditlens.reader.extractor import ExtractionFailed, extract_invoice, llm_schema

GOOD = {"supplier_name": "ABC Trading LLC", "invoice_date": "2026-12-15", "total": 105.5}
BAD_JSON = OutputParserException("broken json")


class FakeLLM:
    """Replays the given replies in order. An exception in the list is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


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
    assert "broken json" in llm.prompts[1]  # the error is fed back to the model
    assert "total" in llm.prompts[2]


def test_gives_up_after_the_retry_cap():
    llm = FakeLLM(*[BAD_JSON] * 5)
    with pytest.raises(ExtractionFailed, match="broken json"):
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
