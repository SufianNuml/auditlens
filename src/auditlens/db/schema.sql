-- AuditLens database. The reasons behind these rules are in docs/database.md.
-- Safe to run again: existing tables and data are kept.
-- Foreign keys only work on connections that run: PRAGMA foreign_keys=ON

CREATE TABLE IF NOT EXISTS suppliers (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  name_normalized TEXT NOT NULL UNIQUE,
  trn TEXT,
  first_seen TEXT NOT NULL,
  invoice_count INTEGER NOT NULL DEFAULT 0 CHECK (invoice_count >= 0),
  times_flagged INTEGER NOT NULL DEFAULT 0 CHECK (times_flagged >= 0)
);

-- Money is TEXT with two decimals ("5145.00"), handled as Decimal in Python.
CREATE TABLE IF NOT EXISTS invoices (
  id INTEGER PRIMARY KEY,
  supplier_id INTEGER NOT NULL REFERENCES suppliers(id),
  invoice_number TEXT,
  invoice_number_normalized TEXT,
  invoice_date TEXT,
  subtotal TEXT CHECK (subtotal GLOB '*[0-9].[0-9][0-9]'),
  vat_amount TEXT CHECK (vat_amount GLOB '*[0-9].[0-9][0-9]'),
  total TEXT CHECK (total GLOB '*[0-9].[0-9][0-9]'),
  currency TEXT NOT NULL DEFAULT 'AED',
  status TEXT NOT NULL CHECK (status IN ('cleared', 'flagged')),
  file_hash TEXT UNIQUE,             -- NULL for invoices from before AuditLens
  created_at TEXT NOT NULL,
  UNIQUE (supplier_id, invoice_number_normalized),
  -- both or neither: a number without its normalized form would escape the unique rule
  CHECK ((invoice_number IS NULL) = (invoice_number_normalized IS NULL))
);

CREATE TABLE IF NOT EXISTS agent_runs (
  id TEXT PRIMARY KEY NOT NULL,      -- uuid, also used as the LangGraph thread_id
  file_name TEXT NOT NULL,
  file_hash TEXT NOT NULL,           -- not unique: the same file can be submitted again
  status TEXT NOT NULL CHECK (status IN (
    'extracting', 'investigating', 'awaiting_review', 'completed', 'error', 'needs_ocr'
  )),
  error TEXT,
  extracted_json TEXT,
  raw_decision TEXT CHECK (raw_decision IN ('clear', 'flag', 'request_info')),
  final_decision TEXT CHECK (final_decision IN ('clear', 'flag', 'request_info')),
  overrides_json TEXT,
  confidence REAL CHECK (confidence BETWEEN 0 AND 1),
  reasoning TEXT,
  draft_email TEXT,                  -- a draft only, never sent
  trace_json TEXT,
  steps INTEGER,
  model TEXT,
  duplicate_of INTEGER REFERENCES invoices(id),
  created_at TEXT NOT NULL,
  finished_at TEXT
);

CREATE TABLE IF NOT EXISTS review_log (
  id INTEGER PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES agent_runs(id),
  reviewer TEXT NOT NULL CHECK (trim(reviewer) <> ''),
  decision TEXT NOT NULL CHECK (decision IN (
    'approve_recommendation', 'override_clear', 'override_flag', 'request_info'
  )),
  reason TEXT,
  decided_at TEXT NOT NULL,
  CHECK (decision NOT LIKE 'override%' OR trim(coalesce(reason, '')) <> '')
);

-- review_log is append-only, even for our own code.
CREATE TRIGGER IF NOT EXISTS review_log_no_update BEFORE UPDATE ON review_log
BEGIN SELECT RAISE(ABORT, 'review_log is append-only'); END;

CREATE TRIGGER IF NOT EXISTS review_log_no_delete BEFORE DELETE ON review_log
BEGIN SELECT RAISE(ABORT, 'review_log is append-only'); END;

-- INSERT OR REPLACE overwrites a row without firing the two triggers above.
CREATE TRIGGER IF NOT EXISTS review_log_no_replace BEFORE INSERT ON review_log
WHEN EXISTS (SELECT 1 FROM review_log WHERE id = NEW.id)
BEGIN SELECT RAISE(ABORT, 'review_log is append-only'); END;
