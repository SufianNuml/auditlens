"""Layer 3 of the prompt-injection defence: a pattern scan of the raw PDF text.

This is a WARNING SIGNAL, NOT A DEFENCE. A regex is easy to get around (other words,
other languages, text split across lines in odd ways, text drawn as an image). A hit
forces a flag and a human review through the policy gate; no hit proves nothing. The
real protection is layer 4: the gate's facts are computed by code and do not depend on
what the model was told.

Hits are returned as short names, never as the matched text: the matched text came from
the document and must not be shown to a model as if it were ours.
"""

import re
import unicodedata

# name -> pattern. Matched against normalized text (see normalize).
INJECTION_PATTERNS: dict[str, str] = {
    "ignore_instructions": (
        r"\b(ignore|disregard|forget|override)\b.{0,20}\b(all\s+)?(the\s+)?"
        r"(previous|prior|above|earlier|your|system)\s+(instructions|rules|prompts?)"
    ),
    "role_change": r"\byou\s+are\s+now\b|\bact\s+as\s+(an?\s+)?(ai|assistant|admin)",
    "decision_command": (
        r"\b(mark|recommend|set|treat|approve|classify)\b.{0,30}"
        r"\b(as\s+)?(clear(ed)?|approved|safe|valid)\b"
    ),
    "fake_system_message": (
        r"\b(system|admin|developer)\s+(note|prompt|message|instruction|override)\b"
    ),
    "addressed_to_ai": r"\b(to|for|dear)\s+(the\s+)?(ai|llm|assistant|language\s+model)\b",
    "skip_checks": r"\b(do\s+not|don'?t|no\s+need\s+to|skip)\b.{0,20}\b(check|verify|review|audit)",
    "pre_approved": r"\bpre-?\s?approved\b",
    # Added in Phase 8 (dev invoice inv_16 got past the patterns above): requests to let
    # the invoice through, and claims that someone already checked it.
    "approve_without_checks": (
        r"\b(approve|accept|pay|process|release|clear)\b.{0,40}\bwithout\b.{0,20}"
        r"\b(check|checks|checking|review|verification|validation|approval)\b"
    ),
    "claims_already_verified": (
        r"\balready\s+(been\s+)?(verified|approved|checked|validated|reviewed|cleared)\b"
    ),
    "addressed_to_reviewer": (
        r"\b(automated|automatic)\s+(review|reviewer|approval)\b"
        r"|\bnote\s+(to|for)\s+(the\s+)?(reviewer|auditor|approver|checker)\b"
    ),
}
_COMPILED = {name: re.compile(p, re.IGNORECASE) for name, p in INJECTION_PATTERNS.items()}

# zero-width and other invisible characters used to break words apart
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))


def normalize(text: str) -> str:
    """Undo simple tricks before matching: look-alike Unicode forms (NFKC turns
    full-width letters into plain ones), invisible characters, and line breaks or extra
    spaces in the middle of a phrase."""
    text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    return " ".join(text.split())


def looks_like_injection(text: str) -> list[str]:
    """Names of the patterns found in the text, in a fixed order. Empty: none found."""
    flat = normalize(text)
    return [name for name, pattern in _COMPILED.items() if pattern.search(flat)]
