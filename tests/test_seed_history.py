import hashlib
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_invoices import generate
from generate_seed_history import build_seed


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    labels = generate(root)
    return root, labels, build_seed(root)


def history_rows(seed, trn):
    return [r for r in seed["invoices"] if r["supplier_trn"] == trn and not r["source_file"]]


def test_eight_suppliers_with_15_digit_trns(world):
    _, _, seed = world
    assert len(seed["suppliers"]) == 8
    assert all(len(s["trn"]) == 15 and s["trn"].isdigit() for s in seed["suppliers"])


def test_each_supplier_has_3_to_12_history_invoices(world):
    _, _, seed = world
    for s in seed["suppliers"]:
        assert 3 <= len(history_rows(seed, s["trn"])) <= 12, s["name"]


def test_one_supplier_has_been_flagged_before(world):
    _, _, seed = world
    flagged = [s for s in seed["suppliers"] if s["times_flagged"] > 0]
    assert len(flagged) == 1
    rows = history_rows(seed, flagged[0]["trn"])
    assert flagged[0]["times_flagged"] == sum(r["status"] == "flagged" for r in rows)


def test_one_consistent_vat_rate(world):
    _, _, seed = world
    for r in seed["invoices"]:
        subtotal = Decimal(r["subtotal"])
        vat = (subtotal * Decimal("0.05")).quantize(Decimal("0.01"), ROUND_HALF_UP)
        assert Decimal(r["vat_amount"]) == vat
        assert Decimal(r["total"]) == subtotal + vat


def test_originals_of_duplicates_are_in_the_seed(world):
    root, _, seed = world
    originals = {r["source_file"]: r for r in seed["invoices"] if r["source_file"]}
    assert set(originals) == {"inv_01_clean.pdf", "inv_02_clean.pdf"}
    for name, row in originals.items():
        pdf = root / "invoices" / name
        assert row["file_sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    exact_dup = (root / "invoices" / "inv_10_duplicate.pdf").read_bytes()
    assert hashlib.sha256(exact_dup).hexdigest() == originals["inv_01_clean.pdf"]["file_sha256"]


def test_new_suppliers_are_not_in_the_seed(world):
    _, labels, seed = world
    names = {s["name"] for s in seed["suppliers"]}
    trns = {s["trn"] for s in seed["suppliers"]}
    new = [lb for lb in labels if lb.scenario == "suspicious_new_supplier"]
    assert len(new) == 2
    for lb in new:
        assert lb.expected_fields.supplier_name not in names
        assert lb.expected_fields.supplier_trn not in trns


def test_known_suppliers_of_test_invoices_are_in_the_seed(world):
    _, labels, seed = world
    trns = {s["trn"] for s in seed["suppliers"]}
    for lb in labels:
        f = lb.expected_fields
        if f and f.supplier_trn and lb.scenario != "suspicious_new_supplier":
            assert f.supplier_trn in trns, lb.file


def test_no_two_seed_invoices_share_supplier_and_number(world):
    _, _, seed = world
    keys = [(r["supplier_trn"], r["invoice_number"]) for r in seed["invoices"]]
    assert len(keys) == len(set(keys))


def test_history_is_older_than_the_test_invoices(world):
    _, _, seed = world
    for r in seed["invoices"]:
        if not r["source_file"]:
            assert r["invoice_date"] <= "2026-08-31"


def test_same_seed_gives_same_history(world):
    root, _, seed = world
    assert build_seed(root) == seed