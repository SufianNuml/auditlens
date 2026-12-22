"""Build data/seed_history.json: the "memory" the database starts with.

Run AFTER generate_invoices.py:   python scripts/generate_seed_history.py

Phase 4's seed_db.py will load this JSON into SQLite (suppliers + invoices tables).
All data is fictional. Same seed -> same file every run.

Two seed rows are the ORIGINALS that inv_10 and inv_11 copy. They have a
`source_file` (a PDF in data/originals). They are not among the 15 test
invoices, so the whole seed can be loaded for every test.
"""

import hashlib
import json
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from auditlens.labels import ExpectedFields, load_labels

ROOT = Path(__file__).resolve().parents[1]
SEED = 7
CENT = Decimal("0.01")
FLAGGED_SUPPLIER_TRN = "100345678900003"  # Al Majaz Logistics: has a flagged history
FLAGGED_COUNT = 2

# 4 more known suppliers. Together with the 4 in known_suppliers.json that makes 8.
EXTRA_SUPPLIERS = [
    {"name": "Najm Al Khaleej Contracting LLC", "trn": "100567890100003"},
    {"name": "Coral Bay Packaging LLC", "trn": "100678901200003"},
    {"name": "Oasis Fleet Services LLC", "trn": "100789012300003"},
    {"name": "Union Steel Traders LLC", "trn": "100890123400003"},
]


def vat_of(subtotal: Decimal) -> Decimal:
    return (subtotal * Decimal("0.05")).quantize(CENT, ROUND_HALF_UP)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def invoice_row(trn, number, when, subtotal, status, source_file=None, sha=None) -> dict:
    vat = vat_of(subtotal)
    return {
        "supplier_trn": trn,
        "invoice_number": number,
        "invoice_date": when.isoformat(),
        "subtotal": str(subtotal),
        "vat_amount": str(vat),
        "total": str(subtotal + vat),
        "status": status,  # cleared | flagged
        "source_file": source_file,  # set only for the originals of duplicate tests
        "file_sha256": sha,
    }


def build_seed(data_dir: Path = ROOT / "data") -> dict:
    rng = random.Random(SEED)
    labels = load_labels(data_dir / "labels")
    known = json.loads((data_dir / "known_suppliers.json").read_text(encoding="utf-8"))
    suppliers = [*known, *EXTRA_SUPPLIERS]

    originals = {
        p.stem: ExpectedFields.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted((data_dir / "originals").glob("orig_*.json"))
    }
    copied = {lb.duplicate_of for lb in labels if lb.duplicate_of}
    assert copied == set(originals), f"duplicates copy {copied}, originals are {set(originals)}"

    # invoice numbers already used by the originals and test invoices (never reuse them for history)
    taken: dict[str, set[str]] = {s["trn"]: set() for s in suppliers}
    for f in [*originals.values(), *(lb.expected_fields for lb in labels)]:
        if f and f.supplier_trn in taken and f.invoice_number:
            taken[f.supplier_trn].add(f.invoice_number)

    rows: list[dict] = []

    # 1) normal history: 3 to 12 older invoices per supplier
    for s in suppliers:
        lo = rng.choice([800, 2000, 5000, 12000])
        hi = lo * rng.choice([3, 4, 6])
        count = rng.randint(3, 12)
        flagged_slots = set(range(FLAGGED_COUNT)) if s["trn"] == FLAGGED_SUPPLIER_TRN else set()
        for k in range(count):
            number = f"INV-{rng.randint(1000, 9999)}"
            while number in taken[s["trn"]]:
                number = f"INV-{rng.randint(1000, 9999)}"
            taken[s["trn"]].add(number)
            when = date(2025, 1, 1) + timedelta(days=rng.randint(0, 607))  # up to 2026-08-31
            subtotal = Decimal(rng.randint(lo // 50, hi // 50) * 50).quantize(CENT)
            status = "flagged" if k in flagged_slots else "cleared"
            rows.append(invoice_row(s["trn"], number, when, subtotal, status))

    # 2) the originals that the duplicate test invoices copy
    for original_id, f in originals.items():
        pdf = data_dir / "originals" / f"{original_id}.pdf"
        rows.append(
            invoice_row(
                f.supplier_trn,
                f.invoice_number,
                date.fromisoformat(f.invoice_date),
                f.subtotal,
                "cleared",
                source_file=pdf.name,
                sha=sha256_of(pdf),
            )
        )

    rows.sort(key=lambda r: (r["supplier_trn"], r["invoice_date"], r["invoice_number"]))

    out_suppliers = []
    for s in suppliers:
        mine = [r for r in rows if r["supplier_trn"] == s["trn"] and r["source_file"] is None]
        out_suppliers.append(
            {
                "name": s["name"],
                "trn": s["trn"],
                "first_seen": min(r["invoice_date"] for r in mine),
                "times_flagged": sum(r["status"] == "flagged" for r in mine),
            }
        )

    # safety checks: the new-supplier test invoices must NOT be in the seed
    seed_names = {s["name"] for s in out_suppliers}
    seed_trns = {s["trn"] for s in out_suppliers}
    for lb in labels:
        f = lb.expected_fields
        if lb.scenario == "suspicious_new_supplier":
            assert f.supplier_name not in seed_names, f"{lb.file}: supplier is in the seed"
            assert f.supplier_trn not in seed_trns, f"{lb.file}: TRN is in the seed"
        elif lb.scenario == "supplier_mismatch":  # a known name with a TRN not on record
            assert f.supplier_name in seed_names, f"{lb.file}: supplier name not in the seed"
            assert f.supplier_trn not in seed_trns, f"{lb.file}: TRN is in the seed"
        elif f and f.supplier_trn:
            assert f.supplier_trn in seed_trns, f"{lb.file}: known supplier missing in seed"

    return {"suppliers": out_suppliers, "invoices": rows}


if __name__ == "__main__":
    seed = build_seed()
    target = ROOT / "data" / "seed_history.json"
    target.write_text(json.dumps(seed, indent=2) + "\n", encoding="utf-8")
    print(f"{'supplier':36} {'invoices':>8} {'flagged':>8}  first_seen")
    for s in seed["suppliers"]:
        n = sum(
            r["supplier_trn"] == s["trn"] and r["source_file"] is None for r in seed["invoices"]
        )
        print(f"{s['name']:36} {n:>8} {s['times_flagged']:>8}  {s['first_seen']}")
    originals = [r for r in seed["invoices"] if r["source_file"]]
    print(f"\nOriginals for duplicate tests: {[r['source_file'] for r in originals]}")
    print(f"Done: {len(seed['suppliers'])} suppliers, {len(seed['invoices'])} invoices -> {target}")
