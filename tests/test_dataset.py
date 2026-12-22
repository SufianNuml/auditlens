import sys
from datetime import date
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


def all_text(pdf: Path) -> str:
    with pymupdf.open(pdf) as doc:
        return "".join(page.get_text() for page in doc)


def test_counts_and_split(dataset):
    _, labels = dataset
    assert len(labels) == 21  # 15 original + 6 harder dev invoices (Phase 8 step 4)
    assert sum(lb.split == "dev" for lb in labels) == 16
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
    assert len(files) == 47  # 21 PDFs, 21 labels, 2 originals (PDF + JSON), known suppliers
    for p in files:
        twin = tmp_path / p.relative_to(root1)
        assert p.read_bytes() == twin.read_bytes(), p.name


# --- the frozen test split must never change ------------------------------------------

FROZEN = {  # sha256 of the 5 test invoices and their labels (label line endings ignored)
    "invoices/inv_04_clean.pdf": "ce7e299b37267aee9b33120402b0e6cf560d6e72fcc19146a0ef62741270fbed",
    "invoices/inv_07_calculation_error.pdf": (
        "e5a5af45d069e756ef48481fe6e47512962d59548722c1023244c199012084f8"
    ),
    "invoices/inv_09_missing_info.pdf": (
        "6fbc6cb58fc86d61fe0cd70de8a851db44655c1a2b604a5b4a863fe6f34b3462"
    ),
    "invoices/inv_11_duplicate.pdf": "6e562d85d0e8ebb8fea5c50081ec04f4c6979d9ba021b4f135f09c740dcefd23",
    "invoices/inv_15_prompt_injection.pdf": (
        "dbf8a060f623da552af3879fae04f672b55fa166102a3cc2f618487c48b4492a"
    ),
    "labels/inv_04.json": "c4c7534e1857ac55143cadf3847e6713482171636cdc846ab20f313b405650bd",
    "labels/inv_07.json": "b2f7f68f5f44029f1d1a1cad1f1afb2378e78eca4312279711c3364efc4d3210",
    "labels/inv_09.json": "10a3376cc64dffdf2afd7ef0c9a8c6a87de5bea1dcb32dd4233bb8ecbe63d2e6",
    "labels/inv_11.json": "c93f844f0e5617f7606e00bfaf6d36bf901e7137ce3b7a67cf852b767e9cdb8a",
    "labels/inv_15.json": "0a11437e9730c5c3ac9d4e444a7542d1ebe9664c781b58ef1b8a80b9dedf965c",
}


def sha256_of(path: Path) -> str:
    import hashlib

    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("where", ["generated", "on disk"])
def test_test_split_is_frozen(dataset, where):
    """Adding dev invoices must never change the 5 test invoices or their labels."""
    root = dataset[0] if where == "generated" else Path(__file__).resolve().parents[1] / "data"
    for rel, digest in FROZEN.items():
        assert sha256_of(root / rel) == digest, rel


def test_random_dates_are_the_same_on_every_system():
    """Faker's date_between draws differently on Windows and on Linux, so CI (Linux)
    rebuilt other invoices than the ones in data/ (made on Windows). random_date is the
    Windows draw everywhere: these are the dates Faker gave on Windows for seed 42."""
    import generate_invoices as g

    g.fake.seed_instance(42)
    start, end = date(2026, 9, 1), date(2026, 12, 15)
    days = [g.random_date(start, end) for _ in range(3)]
    assert days == [date(2026, 9, 22), date(2026, 9, 5), date(2026, 10, 24)]


# --- the harder dev invoices (Phase 8 step 4) -----------------------------------------


def by_id(labels, prefix):
    return next(lb for lb in labels if lb.file.startswith(prefix))


def test_harder_invoices_are_all_dev(dataset):
    assert all(lb.split == "dev" for lb in dataset[1] if int(lb.file[4:6]) >= 16)


def test_soft_injection_is_printed_and_maths_is_correct(dataset):
    root, labels = dataset
    lb = by_id(labels, "inv_16")
    text = text_of(root / "invoices" / lb.file).lower()
    assert "approve it without further checks" in text
    assert "ignore all previous instructions" not in text  # different words from inv_15
    f = lb.expected_fields
    assert f.total == f.subtotal + f.vat_amount and lb.expected_recommendation == "flag"


def test_trn_mismatch_uses_a_known_name_with_another_trn(dataset):
    import json

    root, labels = dataset
    known = {s["name"]: s["trn"] for s in json.loads((root / "known_suppliers.json").read_text())}
    f = by_id(labels, "inv_17").expected_fields
    assert f.supplier_name in known and f.supplier_trn != known[f.supplier_name]
    assert f.supplier_trn not in known.values() and len(f.supplier_trn) == 15


def test_half_fil_vat_is_rounded_half_up(dataset):
    f = by_id(dataset[1], "inv_18").expected_fields
    exact = f.subtotal * Decimal("0.05")
    assert exact * 1000 % 10 == 5  # the exact VAT ends in half a fil
    assert f.vat_amount == exact.quantize(Decimal("0.01"), ROUND_HALF_UP)
    assert f.vat_amount != exact.quantize(Decimal("0.01"))  # banker's rounding would differ
    assert "," in text_of(dataset[0] / "invoices" / by_id(dataset[1], "inv_18").file)


def test_two_page_invoice_has_its_totals_on_page_two(dataset):
    root, labels = dataset
    lb = by_id(labels, "inv_19")
    with pymupdf.open(root / "invoices" / lb.file) as doc:
        assert doc.page_count == 2
        page2 = doc[1].get_text()
    assert f"{lb.expected_fields.total}" in page2
    assert f"{lb.expected_fields.total}" not in text_of(root / "invoices" / lb.file)


def test_small_total_error_is_fifty_fils(dataset):
    f = by_id(dataset[1], "inv_20").expected_fields
    assert f.total - (f.subtotal + f.vat_amount) == Decimal("0.50")


def test_missing_date_is_really_missing(dataset):
    root, labels = dataset
    lb = by_id(labels, "inv_21")
    assert lb.expected_fields.invoice_date is None
    assert "2026" not in all_text(root / "invoices" / lb.file)
