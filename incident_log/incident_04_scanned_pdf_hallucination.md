# Incident 04: a scanned PDF could reach the model, which invents numbers

| | |
|---|---|
| **Found** | Phase 11 failure testing, Scenario 2 (scanned, image-only PDF) |
| **Severity** | High: invented amounts pass the arithmetic check |
| **Status** | Fixed; OCR is planned for v2 |

## What happened

v1 has no OCR. A scanned invoice is a picture with no text, so it must stop with status
`needs_ocr` before the model sees it. To see why, I gave the real model empty text:

```
empty text -> {..., 'line_items': [{'description': 'null', 'quantity': '0', 'unit_price': '0', 'line_total': '0'}], 'subtotal': '0', 'vat_amount': '0', 'total': '0'}
```

The model **invents** a line item and zero amounts. 0 + 0 = 0, so the arithmetic check
would pass on numbers that are not on any invoice.

The old check was "fewer than 50 characters of text means a scan". Real scanners add a
line such as `Scanned by HP OfficeJet Pro 9010 on 2026-12-01 10:22 - page 1 of 1 - 300
dpi`. That line alone is 76 characters, so **a scan with a footer passed as a text PDF**,
and the model got only the footer:

```
footer-only scan -> {'supplier_name': None, 'supplier_trn': None, 'invoice_number': None, ..., 'total': None}
```

The agent would then have asked the supplier for a TRN and amounts that are printed on
the page, instead of telling the reviewer the file needs OCR.

## How it was detected

The failure test used three files: the dataset's scan, a scan with a scanner footer, and
a two-page file (one text page, one scanned page). The model was a `MagicMock`, so the
test could prove whether it was called at all. For the footer file, it was called.

## Root cause

A character count tells you there is *some* text, not that the page *is* text. One
number was standing in for "is this a scan".

## Fix

The reader also looks at each page (`image_only_pages` in `src/auditlens/reader/pdf.py`).
A page that is at least half covered by pictures and has under 150 characters of text is
a scan. `looks_scanned` combines both rules, and the pipeline and all scripts use it. If
any page is a scan, the whole file is `needs_ocr`, because reading only the text pages
would miss part of the invoice.

The threshold comes from the dataset: every real invoice page has 122 to 412 characters
and no page-sized picture. A test makes sure a letterhead (a full-page background picture
with real text on top) does not count as a scan.

After the fix, with the real pipeline and the real model:

```
inv_14_scanned.pdf     status=needs_ocr model_used=[]
scan_footer.pdf        status=needs_ocr model_used=[]
invoices rows: 0 | suppliers rows: 0
```

The model object was never touched. The app shows "No readable text found. OCR is not
supported in v1."

## v2 plan

An `ocr_page` tool using a local engine (Tesseract), so the invoice never leaves the
machine. Its text is marked as OCR output, and the gate always sends an OCR'd invoice to
a person, because OCR misreads digits.

## What I would monitor in production

- The share of uploads ending in `needs_ocr`. A rise means suppliers send scans, and it
  makes the case for v2.

## Lesson

When the model gets no input, it does not say "I see nothing". It makes something up.
Stop bad input before the model, not after.

## Evidence

- `docs/failure_scenarios.md`, Scenario 2
- `tests/test_failure_scenarios.py` (scenario 2, 7 tests, including the other 20 dataset
  invoices still reading as text, and the letterhead)
- Planted bugs caught: dropping the page check, a cover threshold that never matches, a
  character limit below the footer, `and` changed to `or`, the pipeline going back to
  "no text at all"
