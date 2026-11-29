"""
Resume identity = a fingerprint of its CONTENT, never its file name.

Why not the name?
  * two different candidates can both upload "resume.pdf"
  * the same resume can be uploaded under different names

We hash the text that is actually sent to the LLM (already anonymised) with
SHA-256 after collapsing whitespace. A score depends only on that text (plus
the criterion, model and prompt), so:
  * same content, any name         -> same fingerprint -> cache hit  (correct)
  * different content, same name   -> different fingerprint -> no hit (correct)
  * SHA-256 collisions are not a practical concern (2^-256), so there is no
    need to compare texts.
The hash is one-way: the cache never holds resume text.
"""

import hashlib
import re


def normalize_text(text: str) -> str:
    # extraction differences (line breaks, double spaces) must not change identity
    return re.sub(r"\s+", " ", text or "").strip()


def fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def short_id(text: str, fallback: str = "") -> str:
    """16-hex-char id (64 bits) used for UI keys; falls back to `fallback` if no text."""
    source = text if normalize_text(text) else fallback
    return fingerprint(source)[:16]


def jd_doc_id(jd_text: str) -> str:
    """Id of a JD's vectors. Ignores spacing AND capitalisation, like the JD criteria cache."""
    return "jd:" + short_id((jd_text or "").casefold())


def scoped_id(user_id: str, doc_id: str) -> str:
    """Namespaces an id by user, so one user's files/vectors never mix with another's."""
    return f"{user_id}|{doc_id}"