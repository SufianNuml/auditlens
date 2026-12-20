"""Slow tests with the real local model (about 30 s each). Skip them: pytest -m "not llm" """

from pathlib import Path

import httpx
import pytest
from langchain_ollama import ChatOllama

from auditlens.config import settings
from auditlens.labels import load_labels
from auditlens.reader.extractor import extract_invoice
from auditlens.reader.pdf import extract_text

pytestmark = pytest.mark.llm
DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def llm():
    try:
        httpx.get(settings.ollama_base_url, timeout=5)
    except httpx.TransportError:
        pytest.skip(f"Ollama is not running at {settings.ollama_base_url}")
    return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0)


# Dev invoices only. inv_05: the wrong VAT must be copied, not corrected.
# inv_08: the missing TRN must stay empty, not be invented.
@pytest.mark.parametrize("invoice_id", ["inv_05", "inv_08"])
def test_key_fields_of_a_real_invoice(llm, invoice_id):
    label = next(lb for lb in load_labels(DATA / "labels") if lb.file.startswith(invoice_id))
    assert label.split == "dev"
    inv = extract_invoice(extract_text(str(DATA / "invoices" / label.file)), llm)
    expected = label.expected_fields
    for field in ("supplier_name", "supplier_trn", "invoice_number", "vat_amount", "total"):
        assert getattr(inv, field) == getattr(expected, field), field
