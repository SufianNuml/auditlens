"""Draw the architecture diagram as SVG: docs/architecture_diagram.svg by default.

To refresh the PNG, open the SVG in a browser and save a screenshot, or run headless
Edge or Chrome with --screenshot (see docs/architecture.md).

    python scripts/make_architecture_diagram.py [output.svg]
"""

import sys
from html import escape

W, H = 1510, 990
COL = {  # stroke, fill
    "input": ("#c0392b", "#fdecea"),
    "model": ("#d35400", "#fef3e6"),
    "code": ("#1e8449", "#e9f7ef"),
    "readonly": ("#1f618d", "#eaf2fb"),
    "person": ("#7d3c98", "#f4ecf7"),
    "store": ("#566573", "#f2f3f4"),
}
out = []


def box(x, y, w, h, kind, title, lines, tag=None):
    s, f = COL[kind]
    out.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{f}" stroke="{s}" stroke-width="2.5"/>'
    )
    out.append(f'<text x="{x + w / 2}" y="{y + 26}" class="t">{escape(title)}</text>')
    ty = y + 50
    if tag:
        out.append(f'<text x="{x + w / 2}" y="{ty}" class="tag" fill="{s}">{escape(tag)}</text>')
        ty += 21
    for line in lines:
        out.append(f'<text x="{x + w / 2}" y="{ty}" class="b">{escape(line)}</text>')
        ty += 19


def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None, dashed=False, anchor="middle"):
    d = ' stroke-dasharray="7 5"' if dashed else ""
    out.append(
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#2c3e50" stroke-width="2"{d} marker-end="url(#a)"/>'
    )
    if label:
        lx = (x1 + x2) / 2 if lx is None else lx
        ly = (y1 + y2) / 2 - 8 if ly is None else ly
        out.append(
            f'<text x="{lx}" y="{ly}" class="l" text-anchor="{anchor}">{escape(label)}</text>'
        )


# outer boundary: one machine
out.append(
    '<rect x="12" y="72" width="1486" height="768" rx="14" fill="none" stroke="#7f8c8d" stroke-width="2" stroke-dasharray="10 6"/>'
)
out.append(
    '<text x="30" y="828" class="l" text-anchor="start" font-weight="bold">'
    "One machine: the model runs in Ollama on localhost. No cloud API; invoice text never leaves the computer.</text>"
)

# row A
bw, ah = 230, 150
box(
    30,
    100,
    bw,
    ah,
    "input",
    "Supplier PDF",
    ["Uploaded in Streamlit", "Every printed word may", "be written by an attacker"],
    "UNTRUSTED INPUT",
)
box(
    335,
    100,
    bw,
    ah,
    "code",
    "Upload checks",
    [
        "Size limit, %PDF- bytes",
        "Saved as <uuid>.pdf",
        "Same file again: linked",
        "to the earlier run",
    ],
)
box(
    640,
    100,
    bw,
    ah,
    "code",
    "PDF reader (PyMuPDF)",
    ["Text, at most 5 pages", "Scanned page found:", "stop as needs_ocr,", "model never called"],
)
box(
    945,
    100,
    bw,
    ah,
    "model",
    "Extraction LLM",
    [
        "qwen2.5:7b, local",
        "Strict JSON + Pydantic",
        "2 retries; feedback never",
        "quotes the model",
    ],
    "UNTRUSTED OUTPUT",
)
box(
    1250,
    100,
    bw,
    ah,
    "code",
    "Pre-flight facts",
    ["Missing fields", "Injection pattern scan", "Amounts printed in PDF?", "Two totals stated?"],
)
for x1, label in [(260, "bytes"), (565, "file"), (870, "raw text"), (1175, "fields")]:
    arrow(x1, 175, x1 + 75, 175, label, ly=166)

# row B
by, bh = 390, 160
box(
    1250,
    by,
    bw,
    bh,
    "model",
    "Investigation agent",
    ["LangGraph, qwen2.5:7b", "Picks the tools to run", "At most 8 steps, no", "repeated calls"],
    "UNTRUSTED OUTPUT",
)
arrow(1365, 250, 1365, by, "invoice fields + facts", lx=1355, ly=300, anchor="end")
out.append('<text x="1355" y="318" class="l" text-anchor="end">(never the raw PDF text)</text>')

box(
    700,
    by,
    270,
    bh,
    "code",
    "Policy gate",
    [
        "Plain Python, same input,",
        "same answer",
        "Recomputes the facts",
        "Can only make it stricter",
        "Fails closed: flag",
    ],
    "DETERMINISTIC CODE",
)
arrow(1250, 470, 970, 470, "recommendation only", ly=460)
out.append(
    '<text x="1110" y="492" class="l" text-anchor="middle">decision · confidence · reasons</text>'
)

box(
    335,
    by,
    bw,
    bh,
    "person",
    "Human review",
    ["LangGraph interrupt()", "Reviewer decides in", "the Review Queue", "Override needs a reason"],
    "A PERSON DECIDES",
)
arrow(700, 470, 565, 470, "needs a person", ly=460)

box(
    30,
    by,
    bw,
    bh,
    "store",
    "checkpoints.db",
    ["Paused run, thread id", "= run id", "Survives a restart", "Crash: recover() on start"],
)
arrow(335, 455, 260, 455)
arrow(260, 485, 335, 485)
out.append('<text x="297" y="447" class="l" text-anchor="middle">pause</text>')
out.append('<text x="297" y="505" class="l" text-anchor="middle">resume</text>')

# row C
cy, ch = 650, 160
box(
    335,
    cy,
    300,
    ch,
    "code",
    "Record and persist",
    ["Decision written once to", "review_log", "Invoice stored once", "Run closed: completed"],
)
arrow(450, by + bh, 450, cy, "decision + reason", lx=460, ly=605, anchor="start")
arrow(760, by + bh, 600, cy, "no person needed", lx=700, ly=618, anchor="start")

box(
    740,
    cy,
    380,
    ch,
    "store",
    "SQLite: auditlens.db",
    [
        "suppliers · invoices · agent_runs",
        "review_log: append-only",
        "(triggers refuse update and delete)",
    ],
)
arrow(635, 730, 740, 730, "read-write", ly=721)
arrow(900, cy, 900, by + bh, "gate's own queries", lx=910, ly=600, dashed=True, anchor="start")
out.append('<text x="910" y="618" class="l" text-anchor="start">(read-only)</text>')

box(
    1250,
    cy,
    bw,
    ch + 10,
    "readonly",
    "Four tools",
    [
        "verify_calculations",
        "search_duplicates",
        "get_supplier_history",
        "draft_supplier_query",
        "(a draft, never sent)",
    ],
    "READ-ONLY DATABASE",
)
arrow(1335, by + bh, 1335, cy, "tool call", lx=1325, ly=605, anchor="end")
arrow(1395, cy, 1395, by + bh, "result", lx=1405, ly=605, anchor="start")
arrow(1250, 730, 1120, 730, "mode=ro", ly=721)

# legend
ly0 = 870
out.append(f'<text x="30" y="{ly0}" class="ts">Trust boundaries</text>')
items = [
    ("input", "Untrusted input: the PDF"),
    ("model", "Untrusted output: the model"),
    ("code", "Trusted: deterministic code"),
    ("readonly", "Read-only access for tools"),
    ("person", "A person makes the final call"),
    ("store", "Storage"),
]
for i, (k, text) in enumerate(items):
    s, f = COL[k]
    x = 30 + (i % 3) * 490
    y = ly0 + 18 + (i // 3) * 40
    out.append(
        f'<rect x="{x}" y="{y}" width="34" height="24" rx="5" fill="{f}" stroke="{s}" stroke-width="2.5"/>'
    )
    out.append(f'<text x="{x + 46}" y="{y + 17}" class="bs">{escape(text)}</text>')

svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2c3e50"/></marker>
<style>
text {{ font-family: "Segoe UI", Arial, sans-serif; fill: #1c2833; }}
.t {{ font-size: 17px; font-weight: bold; text-anchor: middle; }}
.b {{ font-size: 14px; text-anchor: middle; }}
.tag {{ font-size: 12px; font-weight: bold; text-anchor: middle; letter-spacing: 0.5px; }}
.ts {{ font-size: 17px; font-weight: bold; }}
.bs {{ font-size: 14px; }}
.l {{ font-size: 13px; font-style: italic; fill: #34495e; }}
</style>
</defs>
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="30" y="44" font-size="26" font-weight="bold">AuditLens: how an invoice is investigated, and where trust stops</text>
{chr(10).join(out)}
</svg>
"""
target = sys.argv[1] if len(sys.argv) > 1 else "docs/architecture_diagram.svg"
with open(target, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(svg)
