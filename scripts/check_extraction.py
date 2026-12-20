"""Measure how many invoice fields the local model extracts correctly.

Run:  python scripts/check_extraction.py                 all readable dev invoices
      python scripts/check_extraction.py inv_03 inv_06   only these dev invoices

Needs Ollama. Uses the dev split only: the 5 test invoices stay frozen for Phase 8.
"""

import sys
import time
from decimal import Decimal
from pathlib import Path

import httpx
from langchain_ollama import ChatOllama

from auditlens.config import settings
from auditlens.labels import Label, load_labels
from auditlens.reader.extractor import ExtractionFailed, extract_invoice
from auditlens.reader.pdf import extract_text, is_probably_scanned

DATA = Path(__file__).resolve().parents[1] / "data"
FIELDS = [
    "supplier_name",
    "supplier_trn",
    "invoice_number",
    "invoice_date",
    "subtotal",
    "vat_rate",
    "vat_amount",
    "total",
]


def same(expected, actual) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(actual, Decimal):
        return Decimal(str(expected)) == actual
    return str(expected) == str(actual)


def check_invoice(label: Label, text: str, llm) -> list[str]:
    """Return one line per wrong field. A failed extraction counts as every field wrong."""
    try:
        inv = extract_invoice(text, llm)
    except ExtractionFailed as exc:
        reason = " ".join(str(exc).split())[:150]
        return [f"{field}: extraction failed ({reason})" for field in FIELDS]
    wrong = []
    for field in FIELDS:
        expected, actual = getattr(label.expected_fields, field), getattr(inv, field)
        if not same(expected, actual):
            wrong.append(f"{field}: expected {expected}, got {actual}")
    return wrong


def main(ids: list[str]) -> None:
    labels = [lb for lb in load_labels(DATA / "labels") if lb.split == "dev"]
    unknown = set(ids) - {lb.file[:6] for lb in labels}
    if unknown:
        sys.exit(f"not dev invoices: {', '.join(sorted(unknown))}")
    if ids:
        labels = [lb for lb in labels if lb.file[:6] in ids]

    llm = ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0)
    print(f"model: {settings.ollama_model} | split: dev")
    hits = total = 0
    for label in labels:
        text = extract_text(str(DATA / "invoices" / label.file))
        if is_probably_scanned(text):
            print(f"{label.file:40} skipped (scanned)", flush=True)
            continue
        start = time.perf_counter()
        try:
            wrong = check_invoice(label, text, llm)
        except (ConnectionError, httpx.TransportError) as exc:
            sys.exit(f"Cannot reach Ollama at {settings.ollama_base_url}: {exc}")
        correct = len(FIELDS) - len(wrong)
        hits += correct
        total += len(FIELDS)
        seconds = time.perf_counter() - start
        print(f"{label.file:40} {correct}/{len(FIELDS)}  {seconds:.0f}s", flush=True)
        for line in wrong:
            print(f"    {line}", flush=True)
    if total:
        print(f"\nfield accuracy: {hits}/{total} = {hits / total:.0%}")


if __name__ == "__main__":
    main(sys.argv[1:])
