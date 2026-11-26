"""
Small in-memory TTL + LRU caches (no external service, no extra cost).

Two caches:
  * score_cache : (scope, scoring-prompt-version, model, resume fingerprint,
                   criterion)  ->  score 0-10
  * jd_cache    : (scope, jd-prompt-version, model, JD fingerprint) -> criteria

Keys contain only hashes / short criterion text, never resume text.
Entries expire (privacy + tidiness) and the cache is size-bounded.
The cache lives in the server process, so it is emptied when Render
restarts or spins the service down.

Settings (environment variables):
    CACHE_ENABLED=1            set 0 to switch all caching off
    SCORE_CACHE_TTL_DAYS=30    JD_CACHE_TTL_DAYS=7
    SCORE_CACHE_MAX=50000      JD_CACHE_MAX=200
"""

import hashlib
import os
import threading
import time
from collections import OrderedDict

from  processing.fingerprint import fingerprint, normalize_text
from  session_service.current_session import current_session

ENABLED = os.getenv("CACHE_ENABLED", "1") != "0"


class TTLCache:
    """Thread-safe LRU cache whose entries expire after `ttl` seconds."""

    def __init__(self, ttl, max_entries, clock=time.monotonic):
        self.ttl = float(ttl)
        self.max_entries = int(max_entries)
        self._clock = clock
        self._data = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if not ENABLED:
            return None
        with self._lock:
            item = self._data.get(key)
            if item is not None and self._clock() - item[0] < self.ttl:
                self._data.move_to_end(key)
                self.hits += 1
                return item[1]
            if item is not None:
                del self._data[key]          # expired
            self.misses += 1
            return None

    def set(self, key, value):
        if not ENABLED:
            return
        with self._lock:
            self._data[key] = (self._clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self):
        with self._lock:
            self._data.clear()

    def __len__(self):
        return len(self._data)


DAY = 86400
score_cache = TTLCache(
    ttl=float(os.getenv("SCORE_CACHE_TTL_DAYS", "30")) * DAY,
    max_entries=int(os.getenv("SCORE_CACHE_MAX", "50000")),
)
jd_cache = TTLCache(
    ttl=float(os.getenv("JD_CACHE_TTL_DAYS", "7")) * DAY,
    max_entries=int(os.getenv("JD_CACHE_MAX", "200")),
)


def cache_scope() -> str:
    """Entries are private to the logged-in user."""
    return current_session.user_id or current_session.email or "anonymous"


def normalize_criterion(criterion: str) -> str:
    return normalize_text(criterion).casefold()


def score_key(prompt_version, model, cv_fingerprint, criterion):
    return (
        "score", cache_scope(), prompt_version, model,
        cv_fingerprint, normalize_criterion(criterion),
    )


def jd_key(prompt_version, model, jd_text):
    jd_hash = hashlib.sha256(
        normalize_text(jd_text).casefold().encode("utf-8")
    ).hexdigest()
    return ("jd", cache_scope(), prompt_version, model, jd_hash)