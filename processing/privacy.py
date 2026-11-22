"""
Best-effort PII redaction for resume text (regular expressions only).

Runs on the extracted CV text BEFORE it is sent to the LLM and BEFORE it is
stored, so contact details never leave the server or reach the database.

Redacted (replaced with "XXX"):
    * e-mail addresses
    * phone / mobile numbers (10-15 digits, with or without +country code,
      spaces, dashes, dots or brackets)
    * URLs and profile links (LinkedIn, GitHub, portfolio sites, ...)
    * Indian PAN numbers (and 12-digit Aadhaar-style numbers, which are
      caught by the phone rule)

NOT redacted: names and postal addresses. These cannot be reliably found
with regular expressions; catching them needs NER or an LLM pass.
"""

import re

REDACTION = "XXX"

_EMAIL = re.compile(
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}"
)

_URL = re.compile(
    r"""(?ix)
    (?:
        \b(?:https?://|www\.)[^\s<>()\[\]"']+
      |
        \b(?:linkedin|github|gitlab|twitter|facebook|instagram|behance|
             medium|leetcode|codechef|codeforces|hackerrank|kaggle)
        \.com/[^\s<>()\[\]"']+
    )
    """
)

_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

# A run of digits that may contain spaces/tabs, dots, dashes and brackets
# (never newlines). Validated by _redact_phone before it is replaced.
_PHONE_CANDIDATE = re.compile(r"(?<![\w.])\+?\(?\d[\d \t().\-]{8,}\d(?![\w])")

# e.g. "8.75" - a CGPA/percentage. Phone numbers don't contain these.
_DECIMAL = re.compile(r"(?<!\d)\d{1,2}\.\d{1,3}(?!\d)")


def _is_year(token: str) -> bool:
    return len(token) == 4 and 1900 <= int(token) <= 2100


def _redact_phone(match: re.Match) -> str:

    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)

    if not 10 <= len(digits) <= 15:
        return raw

    tokens = re.findall(r"\d+", raw)

    # "2016 - 2019 - 2023" style year ranges
    if all(_is_year(t) for t in tokens):
        return raw

    # CGPA / percentage lists such as "8.75 9.12 8.64 9.01"
    if "+" not in raw and _DECIMAL.search(raw):
        return raw

    return REDACTION


def redact_pii(text: str) -> str:
    """Return `text` with contact details replaced by 'XXX'."""

    if not text:
        return text

    text = _EMAIL.sub(REDACTION, text)
    text = _URL.sub(REDACTION, text)
    text = _PAN.sub(REDACTION, text)
    text = _PHONE_CANDIDATE.sub(_redact_phone, text)

    return text