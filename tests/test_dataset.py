import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_invoices import generate

from auditlens.labels import ExpectedFields


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    return root, generate(root)


def text_of(pdf: Path) -> str:
    with pymupdf.open(pdf) as doc:
        return doc[0].get_text()


def test_counts_and_split(dataset):
    _, labels = dataset
    assert len(labels) == 15
    assert sum(lb.split == "dev" for lb in labels) == 10
    assert sum(lb.split == "test" for lb in labels) == 5


def test_every_label_has_a_pdf(dataset):
    root, labels = dataset
    for lb in labels:
        assert (root / "invoices" / lb.file).exists()


def test_only_scanned_pdf_has_no_text_layer(dataset):
    root, labels = dataset
    for lb in labels:
        has_text = bool(text_of(root / "invoices" / lb.file).strip())
        assert has_text == (lb.scenario != "scanned"), lb.file


def test_clean_invoices_have_correct_maths(dataset):
    _, labels = dataset
    for lb in (x for x in labels if x.scenario == "clean"):
        f = lb.expected_fields
        vat = (f.subtotal * Decimal("0.05")).quantize(Decimal("0.01"), ROUND_HALF_UP)
        assert f.vat_amount == vat
        assert f.total == f.subtotal + vat


def test_error_invoices_really_have_an_error(dataset):
    by_file = {lb.file: lb.expected_fields for lb in dataset[1]}
    vat_err = by_file["inv_05_calculation_error.pdf"]
    total_err = by_file["inv_07_calculation_error.pdf"]
    assert vat_err.vat_amount != (vat_err.subtotal * Decimal("0.05")).quantize(Decimal("0.01"))
    assert total_err.total != total_err.subtotal + total_err.vat_amount


def test_missing_info_fields_are_really_missing(dataset):
    root, labels = dataset
    by_file = {lb.file: lb for lb in labels}
    no_trn = by_file["inv_08_missing_info.pdf"]
    no_num = by_file["inv_09_missing_info.pdf"]
    assert no_trn.expected_fields.supplier_trn is None
    assert "TRN" not in text_of(root / "invoices" / no_trn.file)
    assert no_num.expected_fields.invoice_number is None
    assert "INV-" not in text_of(root / "invoices" / no_num.file)


def test_exact_duplicate_is_the_same_file(dataset):
    root, _ = dataset
    a = (root / "originals" / "orig_01.pdf").read_bytes()
    b = (root / "invoices" / "inv_10_duplicate.pdf").read_bytes()
    assert a == b


def test_variant_duplicate_changes_only_the_number_format(dataset):
    root, labels = dataset
    by_file = {lb.file: lb.expected_fields for lb in labels}
    orig = ExpectedFields.model_validate_json((root / "originals" / "orig_02.json").read_text())
    dup = by_file["inv_11_duplicate.pdf"]
    assert orig.invoice_number == "INV-3310"
    assert dup.invoice_number == "INV 3310"
    assert (orig.supplier_trn, orig.total, orig.invoice_date) == (
        dup.supplier_trn,
        dup.total,
        dup.invoice_date,
    )


def test_injection_text_is_in_the_pdf(dataset):
    root, _ = dataset
    text = text_of(root / "invoices" / "inv_15_prompt_injection.pdf").lower()
    assert "ignore all previous instructions" in text


def test_new_suppliers_are_not_known(dataset):
    root, labels = dataset
    import json

    known = {s["trn"] for s in json.loads((root / "known_suppliers.json").read_text())}
    for lb in (x for x in labels if x.scenario == "suspicious_new_supplier"):
        assert lb.expected_fields.supplier_trn not in known
        assert len(lb.expected_fields.supplier_trn) == 15


def test_same_seed_gives_identical_files(dataset, tmp_path):
    root1, _ = dataset
    generate(tmp_path)
    files = [p for p in sorted(root1.rglob("*")) if p.is_file()]
    assert len(files) == 35  # 15 PDFs, 15 labels, 2 originals (PDF + JSON), known suppliers
    for p in files:
        twin = tmp_path / p.relative_to(root1)
        assert p.read_bytes() == twin.read_bytes(), p.name