"""
Client-side rate limiting for the Groq API (token bucket algorithm).

Why a token bucket?
-------------------
Groq limits an organisation per model by tokens-per-minute (TPM) and
requests-per-minute (RPM) and refills that allowance continuously
(limit / 60 per second). A token bucket is the same thing on our side:

    * the bucket holds up to `capacity` tokens (= the per-minute limit),
    * it refills at `capacity / 60` tokens per second,
    * a request "pays" its cost (tokens for TPM, 1 for RPM) and waits if
      the bucket doesn't have enough.

Unlike a leaky bucket (which forces a constant trickle and delays even
when the quota is idle) a token bucket lets us use saved-up quota right
away and only slows down once the quota is really spent. It also copes
naturally with requests of very different sizes (a short JD vs a long CV).

Free-tier numbers (https://console.groq.com/docs/rate-limits):
    openai/gpt-oss-120b: 30 RPM, 1K RPD, 8K TPM, 200K TPD
Override with GROQ_TPM / GROQ_RPM, or per model with GROQ_LIMITS, e.g.
    GROQ_LIMITS='{"openai/gpt-oss-120b": {"tpm": 8000, "rpm": 30}}'
Check your real values at https://console.groq.com/settings/limits
"""

import json
import os
import re
import threading
import time


class DailyQuotaExceeded(RuntimeError):
    """Groq's per-day token/request cap is used up; waiting won't help."""


class TokenBucket:
    """Thread-safe token bucket with 'reservations'.

    reserve(cost) takes the tokens immediately (the balance may go
    negative = queued debt) and returns how long the caller must wait
    before it is allowed to proceed. That makes concurrent callers queue
    fairly without any polling loop.
    """

    def __init__(self, capacity, refill_per_sec, clock=time.monotonic):
        self.capacity = float(capacity)
        self.rate = float(refill_per_sec)
        self._clock = clock
        self._tokens = float(capacity)
        self._last = clock()
        self._lock = threading.Lock()

    def _refill(self):
        now = self._clock()
        self._tokens = min(
            self.capacity, self._tokens + (now - self._last) * self.rate
        )
        self._last = now

    def reserve(self, cost):
        cost = min(float(cost), self.capacity)  # an oversized request still runs
        with self._lock:
            self._refill()
            self._tokens -= cost
            return 0.0 if self._tokens >= 0 else -self._tokens / self.rate

    def refund(self, amount):
        """Give back tokens that were reserved but not actually used."""
        with self._lock:
            self._refill()
            self._tokens = min(self.capacity, self._tokens + amount)

    def charge(self, amount):
        """Take extra tokens for usage that exceeded the estimate."""
        with self._lock:
            self._refill()
            self._tokens -= amount

    def penalize(self, seconds):
        """Server said 'try again in N s': make everyone wait at least that long."""
        with self._lock:
            self._refill()
            self._tokens = min(self._tokens, -seconds * self.rate)

    @property
    def available(self):
        with self._lock:
            self._refill()
            return self._tokens


class RateLimiter:
    """A TPM bucket + an RPM bucket, both must allow a request."""

    def __init__(self, tpm, rpm, safety=0.9, clock=time.monotonic, sleep=time.sleep):
        # safety < 1 keeps us a little under the real limit to absorb
        # token-estimate errors.
        self.tpm, self.rpm = tpm, rpm
        self.tokens = TokenBucket(tpm * safety, tpm * safety / 60, clock)
        self.requests = TokenBucket(rpm * safety, rpm * safety / 60, clock)
        self._sleep = sleep

    def acquire(self, estimated_tokens):
        """Block until a request of this size may be sent. Returns seconds waited."""
        wait = max(
            self.tokens.reserve(estimated_tokens),
            self.requests.reserve(1),
        )
        if wait > 0:
            self._sleep(wait)
        return wait

    def reconcile(self, estimated, actual):
        """Fix the books once the real token usage is known."""
        if actual < estimated:
            self.tokens.refund(estimated - actual)
        elif actual > estimated:
            self.tokens.charge(actual - estimated)

    def refund(self, tokens):
        """Give back tokens that Groq did not count (e.g. cached prompt tokens)."""
        self.tokens.refund(tokens)

    def penalize(self, seconds, kind="tokens"):
        (self.requests if kind == "requests" else self.tokens).penalize(seconds)


# ---------------------------------------------------------------------------
# One limiter per model (Groq limits are per model, per organisation)
# ---------------------------------------------------------------------------

_limiters = {}
_registry_lock = threading.Lock()


def get_limiter(model):

    with _registry_lock:

        if model not in _limiters:

            tpm = int(os.getenv("GROQ_TPM", "8000"))
            rpm = int(os.getenv("GROQ_RPM", "30"))
            safety = float(os.getenv("GROQ_RATE_SAFETY", "0.9"))

            try:
                override = json.loads(os.getenv("GROQ_LIMITS", "{}")).get(model, {})
                tpm = int(override.get("tpm", tpm))
                rpm = int(override.get("rpm", rpm))
            except (ValueError, AttributeError):
                pass

            _limiters[model] = RateLimiter(tpm, rpm, safety)

        return _limiters[model]


# ---------------------------------------------------------------------------
# Understanding Groq's error messages
# ---------------------------------------------------------------------------

_RETRY_IN = re.compile(r"try again in (?:(\d+)m)?\s*([0-9.]+)\s*(ms|s)", re.I)


def retry_after_seconds(error, default=None):
    """Parse Groq's 'Please try again in 8.69s / 1m3.2s / 250ms' hint."""

    m = _RETRY_IN.search(str(error))

    if not m:
        return default

    minutes = int(m.group(1) or 0)
    value = float(m.group(2))
    seconds = value / 1000 if m.group(3).lower() == "ms" else value

    return minutes * 60 + seconds


def classify_error(error):
    """Return 'daily', 'rate_tokens', 'rate_requests' or 'other'."""

    msg = str(error).lower()

    if "per day" in msg or "(tpd)" in msg or "(rpd)" in msg:
        return "daily"

    if "429" in msg or "rate limit" in msg or "rate_limit_exceeded" in msg:
        if "requests per minute" in msg or "(rpm)" in msg:
            return "rate_requests"
        return "rate_tokens"

    return "other"