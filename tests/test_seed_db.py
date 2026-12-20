import json
import sqlite3
import sys
from pathlib import Path

import pytest

from auditlens.db.repo import connect, normalize_invoice_number, normalize_supplier_name
from auditlens.labels import load_labels
from auditlens.reader.pdf import sha256_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from seed_db import SEED_FILE, count_rows, seed

EMPTY = {"suppliers": 0, "invoices": 0, "agent_runs": 0, "review_log": 0}


def dump(path: str) -> list[str]:
    conn = sqlite3.connect(path)
    lines = list(conn.iterdump())
    conn.close()
    return lines


def test_seed_is_complete_and_the_same_every_time(tmp_path):
    a, b = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    assert seed(a) == {**EMPTY, "suppliers": 8, "invoices": 57}
    seed(b)
    assert dump(a) == dump(b)


def test_database_with_data_is_not_touched(tmp_path):
    path = str(tmp_path / "a.db")
    seed(path)
    before = dump(path)
    with pytest.raises(ValueError, match="already has data"):
        seed(path)
    assert dump(path) == before


def test_bad_seed_file_loads_nothing(tmp_path):
    data = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    data["invoices"].append(data["invoices"][0])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    path = str(tmp_path / "a.db")
    with pytest.raises(sqlite3.IntegrityError):
        seed(path, bad)
    conn = connect(path)
    assert count_rows(conn) == EMPTY
    conn.close()


def test_only_the_duplicate_invoices_match_the_database(tmp_path):
    path = str(tmp_path / "a.db")
    seed(path)
    conn = connect(path, read_only=True)
    for lb in load_labels(ROOT / "data" / "labels"):
        file_hash = sha256_file(str(ROOT / "data" / "invoices" / lb.file))
        f = lb.expected_fields
        found = conn.execute(
            "SELECT count(*) FROM invoices i JOIN suppliers s ON s.id = i.supplier_id"
            " WHERE i.file_hash = ? OR (s.name_normalized = ? AND i.invoice_number_normalized = ?)",
            (
                file_hash,
                normalize_supplier_name(f.supplier_name) if f else None,
                normalize_invoice_number(f.invoice_number) if f and f.invoice_number else None,
            ),
        ).fetchone()[0]
        assert found == (lb.scenario == "duplicate"), lb.file
    conn.close()
