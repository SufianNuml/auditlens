import sqlite3

import pytest

from auditlens.db.repo import (
    append_review,
    connect,
    create_run,
    get_or_create_supplier,
    init_db,
    insert_invoice,
    list_runs,
    load_run,
    normalize_invoice_number,
    normalize_supplier_name,
    transaction,
    update_run,
)
from auditlens.schemas import Invoice


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "t.db")
    init_db(path)
    return path


@pytest.fixture
def conn(db):
    connection = connect(db)
    yield connection
    connection.close()


@pytest.fixture
def ro(db):
    connection = connect(db, read_only=True)
    yield connection
    connection.close()


def invoice(**changes) -> Invoice:
    data = {
        "supplier_name": "ABC Trading LLC",
        "supplier_trn": "100123456700003",
        "invoice_number": "INV-1025",
        "invoice_date": "2026-12-15",
        "total": 5145,
    }
    return Invoice.model_validate({**data, **changes})


def count(conn, table: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def supplier_counts(conn) -> list[tuple]:
    return [tuple(r) for r in conn.execute("SELECT invoice_count, times_flagged FROM suppliers")]


# ------------------------------------------------------------------ read-only connection
@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO suppliers (name, name_normalized, first_seen) VALUES ('b', 'b', 'x')",
        "UPDATE suppliers SET name = 'z'",
        "DELETE FROM suppliers",
        "DROP TABLE suppliers",
    ],
)
def test_read_only_connection_cannot_write(conn, ro, sql):
    get_or_create_supplier(conn, "ABC Trading LLC")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        ro.execute(sql)


def test_read_only_connection_sees_new_data_after_a_blocked_write(conn, ro):
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("DELETE FROM suppliers")
    assert count(ro, "suppliers") == 0
    get_or_create_supplier(conn, "ABC Trading LLC")
    assert count(ro, "suppliers") == 1


def test_read_only_connection_does_not_create_a_database(tmp_path):
    path = tmp_path / "nope.db"
    with pytest.raises(sqlite3.OperationalError):
        connect(str(path), read_only=True)
    assert not path.exists()


def test_folder_names_with_special_characters_work(tmp_path):
    folder = tmp_path / "my data #1 50%"
    folder.mkdir()
    path = str(folder / "t.db")
    init_db(path)
    connection = connect(path, read_only=True)
    assert count(connection, "suppliers") == 0
    connection.close()


def test_init_db_keeps_existing_data(db, conn):
    get_or_create_supplier(conn, "ABC Trading LLC")
    init_db(db)
    assert count(conn, "suppliers") == 1


# ------------------------------------------------------------------ normalization
def test_invoice_number_spellings_are_equal():
    spellings = ["INV-1025", "INV 1025", "inv_1025", " Inv/1025 "]
    assert {normalize_invoice_number(s) for s in spellings} == {"INV1025"}


def test_supplier_name_spellings_are_equal():
    spellings = ["ABC Trading LLC", "abc  trading, L.L.C.", " ABC TRADING LLC "]
    assert {normalize_supplier_name(s) for s in spellings} == {"abc trading llc"}


# ------------------------------------------------------------------ invoices and suppliers
def test_invoice_is_stored_with_its_supplier(conn):
    insert_invoice(conn, invoice(), "cleared", "hash1")
    insert_invoice(conn, invoice(invoice_number="INV-2"), "flagged", "hash2")
    assert supplier_counts(conn) == [(2, 1)]
    row = conn.execute("SELECT * FROM invoices").fetchone()
    assert (row["total"], row["invoice_date"]) == ("5145.00", "2026-12-15")


@pytest.mark.parametrize(
    ("changes", "file_hash"),
    [
        ({"invoice_number": "inv 1025"}, "hash2"),  # same number, other spelling
        ({"invoice_number": "INV-2"}, "hash1"),  # same file
        ({"supplier_name": "New Co", "invoice_number": "INV-2"}, "hash1"),
    ],
)
def test_duplicate_is_refused_and_leaves_nothing_behind(conn, changes, file_hash):
    insert_invoice(conn, invoice(), "cleared", "hash1")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        insert_invoice(conn, invoice(**changes), "flagged", file_hash)
    assert count(conn, "invoices") == 1
    assert supplier_counts(conn) == [(1, 0)]


def test_two_suppliers_may_use_the_same_number(conn):
    insert_invoice(conn, invoice(), "cleared")
    other = invoice(supplier_name="Other Co", supplier_trn="100999888700003")
    insert_invoice(conn, other, "cleared")
    assert count(conn, "invoices") == 2


@pytest.mark.parametrize("number", [None, "", "---"])
def test_invoices_without_a_number_can_be_stored(conn, number):
    insert_invoice(conn, invoice(invoice_number=number), "cleared")
    insert_invoice(conn, invoice(invoice_number=number), "cleared")
    assert count(conn, "invoices") == 2


def test_invoice_without_supplier_name_is_refused(conn):
    with pytest.raises(ValueError, match="supplier name"):
        insert_invoice(conn, invoice(supplier_name=None), "cleared")


def test_known_trn_is_never_overwritten(conn):
    first = get_or_create_supplier(conn, "ABC Trading LLC")
    for trn in ("100123456700003", "999999999999999"):
        assert get_or_create_supplier(conn, "ABC TRADING L.L.C.", trn) == first
    assert conn.execute("SELECT trn FROM suppliers").fetchone()[0] == "100123456700003"


def test_the_same_trn_under_another_name_is_the_same_supplier(conn):
    """Scenario 7: "GULF TECH TRADING CO" with Gulf Tech's TRN is Gulf Tech."""
    first = get_or_create_supplier(conn, "Gulf Tech Trading LLC", "100123456700003")
    assert get_or_create_supplier(conn, "GULF TECH TRADING CO", "100123456700003") == first
    assert count(conn, "suppliers") == 1


def test_a_new_name_without_a_trn_is_a_new_supplier(conn):
    first = get_or_create_supplier(conn, "Gulf Tech Trading LLC", "100123456700003")
    assert get_or_create_supplier(conn, "GULF TECH TRADING CO") != first


def test_a_trn_shared_by_two_suppliers_is_never_guessed(conn):
    for name in ("Alpha LLC", "Beta LLC"):  # as older data might hold
        conn.execute(
            "INSERT INTO suppliers (name, name_normalized, trn, first_seen)"
            " VALUES (?, ?, '100123456700003', '2026-01-01')",
            (name, normalize_supplier_name(name)),
        )
    new = get_or_create_supplier(conn, "Gamma LLC", "100123456700003")
    assert count(conn, "suppliers") == 3 and new not in (1, 2)


def test_money_in_the_wrong_format_is_refused(conn):
    supplier = get_or_create_supplier(conn, "ABC Trading LLC")
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        conn.execute(
            "INSERT INTO invoices (supplier_id, total, status, created_at)"
            " VALUES (?, '5145', 'cleared', 'x')",
            (supplier,),
        )


# ------------------------------------------------------------------ transactions
def test_crash_halfway_saves_nothing(conn):
    run_id = create_run(conn, "a.pdf", "hash1")

    def save_then_crash():
        with transaction(conn):
            insert_invoice(conn, invoice(), "cleared")
            append_review(conn, run_id, "sufian", "approve_recommendation")
            raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        save_then_crash()
    assert not conn.in_transaction
    assert [count(conn, t) for t in ("suppliers", "invoices", "review_log")] == [0, 0, 0]


def test_failed_inner_step_keeps_the_rest(conn):
    run_id = create_run(conn, "a.pdf", "hash1")
    insert_invoice(conn, invoice(), "cleared", "hash1")
    with transaction(conn):
        with pytest.raises(sqlite3.IntegrityError):
            insert_invoice(conn, invoice(supplier_name="New Co"), "cleared", "hash1")
        append_review(conn, run_id, "sufian", "approve_recommendation")
    assert [count(conn, t) for t in ("suppliers", "invoices", "review_log")] == [1, 1, 1]


# ------------------------------------------------------------------ runs
def test_run_round_trip(conn, ro):
    run_id = create_run(conn, "a.pdf", "hash1")
    assert load_run(ro, run_id)["status"] == "extracting"
    trace = [{"tool": "verify_calculations"}]
    update_run(conn, run_id, status="awaiting_review", raw_decision="clear", trace_json=trace)
    run = load_run(ro, run_id)
    assert (run["raw_decision"], run["trace_json"], run["finished_at"]) == ("clear", trace, None)
    update_run(conn, run_id, status="completed", final_decision="flag")
    run = load_run(ro, run_id)
    assert (run["raw_decision"], run["final_decision"]) == ("clear", "flag")
    assert run["finished_at"]


def test_list_runs_by_status_oldest_first(conn):
    ids = [create_run(conn, f"{n}.pdf", "same hash") for n in range(3)]
    for run_id in ids[1:]:
        update_run(conn, run_id, status="awaiting_review")
    assert [r["id"] for r in list_runs(conn)] == ids
    assert [r["id"] for r in list_runs(conn, status="awaiting_review")] == ids[1:]


def test_bad_run_updates_are_refused(conn):
    run_id = create_run(conn, "a.pdf", "hash1")
    with pytest.raises(ValueError, match="id"):
        update_run(conn, run_id, id="other")
    with pytest.raises(LookupError):
        update_run(conn, "no such run", status="error")
    with pytest.raises(sqlite3.IntegrityError):
        update_run(conn, run_id, status="done")
    assert load_run(conn, "no such run") is None


# ------------------------------------------------------------------ review log
@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE review_log SET reviewer = 'someone else'",
        "DELETE FROM review_log",
        (
            "INSERT OR REPLACE INTO review_log (id, run_id, reviewer, decision, decided_at)"
            " SELECT id, run_id, 'someone else', decision, decided_at FROM review_log"
        ),
    ],
)
def test_review_log_is_append_only(conn, sql):
    run_id = create_run(conn, "a.pdf", "hash1")
    append_review(conn, run_id, "sufian", "approve_recommendation")  # triggers need a row
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(sql)
    assert [r["reviewer"] for r in conn.execute("SELECT * FROM review_log")] == ["sufian"]


@pytest.mark.parametrize("reason", [None, "", "  "])
@pytest.mark.parametrize("decision", ["override_clear", "override_flag"])
def test_override_needs_a_reason(conn, decision, reason):
    run_id = create_run(conn, "a.pdf", "hash1")
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        append_review(conn, run_id, "sufian", decision, reason)
    append_review(conn, run_id, "sufian", decision, "Supplier confirmed by phone")


def test_review_needs_an_existing_run(conn):
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        append_review(conn, "no such run", "sufian", "request_info")
