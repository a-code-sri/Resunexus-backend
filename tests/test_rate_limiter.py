"""
Run from the backend folder:   python tests/test_rate_limiter.py
(also works with pytest). No network / API key needed.
"""
import os
import random
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm_service.rate_limiter import (
    RateLimiter, TokenBucket, classify_error, retry_after_seconds,
)


class FakeClock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


class FakeGroq:
    """Mimics Groq's server: a token bucket (capacity = limit, refill = limit/60)
    that answers 429 with the same message shape as the real API."""

    def __init__(self, clock, tpm=8000, rpm=30):
        self.clock, self.tpm, self.rpm = clock, tpm, rpm
        self.tok, self.req, self.last = float(tpm), float(rpm), clock()
        self.rejected = 0

    def call(self, tokens):
        now = self.clock(); dt = now - self.last; self.last = now
        self.tok = min(self.tpm, self.tok + dt * self.tpm / 60)
        self.req = min(self.rpm, self.req + dt * self.rpm / 60)
        if tokens > self.tok or self.req < 1:
            self.rejected += 1
            wait = max((tokens - self.tok) * 60 / self.tpm, 0)
            raise RuntimeError(
                f"Error code: 429 - Rate limit reached ... tokens per minute (TPM): "
                f"Limit {self.tpm}, Used {self.tpm - self.tok:.0f}, Requested {tokens}. "
                f"Please try again in {wait:.4f}s."
            )
        self.tok -= tokens; self.req -= 1


def test_burst_then_smooth():
    c = FakeClock()
    b = TokenBucket(capacity=7200, refill_per_sec=120, clock=c)
    assert [b.reserve(2400) for _ in range(3)] == [0, 0, 0]      # saved-up quota used at once
    assert abs(b.reserve(2400) - 20.0) < 1e-6                     # 4th must wait 2400/120 s
    c.t += 20                                                     # time passes -> refilled
    assert b.reserve(0) == 0


def test_refund_charge_penalize():
    c = FakeClock()
    b = TokenBucket(1000, 100, clock=c)
    b.reserve(800); b.refund(500)
    assert abs(b.available - 700) < 1e-6
    b.charge(300)
    assert abs(b.available - 400) < 1e-6
    b.penalize(5)                                                 # next caller waits >= 5 s
    assert abs(b.reserve(0.0001) - 5.0) < 1e-3
    b.refund(10**9)
    assert b.available <= b.capacity


def test_concurrent_callers_queue_fairly():
    c = FakeClock()                                               # frozen clock: no refill
    b = TokenBucket(7200, 120, clock=c)
    waits, lock = [], threading.Lock()

    def worker():
        w = b.reserve(1000)
        with lock: waits.append(w)

    ts = [threading.Thread(target=worker) for _ in range(20)]
    [t.start() for t in ts]; [t.join() for t in ts]
    free = sum(1 for w in waits if w == 0)
    assert free == 7                                              # only 7200//1000 fit immediately
    assert abs(max(waits) - (20 * 1000 - 7200) / 120) < 1e-6      # the rest queue behind each other
    assert len({round(w, 6) for w in waits if w > 0}) == 13       # each queued caller gets its own slot


def test_never_triggers_429_against_simulated_groq():
    random.seed(7)
    c = FakeClock()
    server = FakeGroq(c)
    lim = RateLimiter(8000, 30, safety=0.9, clock=c, sleep=c.sleep)
    start = c.t
    for _ in range(150):
        estimate = random.randint(400, 3500)
        actual = int(estimate * random.uniform(0.7, 1.08))        # estimates are rough
        lim.acquire(estimate)
        server.call(actual)                                       # would raise on a 429
        lim.reconcile(estimate, actual)
    assert server.rejected == 0
    print(f"  150 calls, 0 rejections, {c.t - start:.0f}s simulated")


def test_unbounded_burst_would_get_429s():
    """Sanity check of the simulator: without the limiter Groq does reject."""
    c = FakeClock(); server = FakeGroq(c)
    rejected = 0
    for _ in range(10):
        try: server.call(2400)
        except RuntimeError: rejected += 1
    assert rejected > 0


def test_rpm_limit_respected():
    c = FakeClock(); server = FakeGroq(c, tpm=10**9, rpm=30)
    lim = RateLimiter(10**9, 30, safety=0.9, clock=c, sleep=c.sleep)
    for _ in range(100):
        lim.acquire(10); server.call(10)
    assert server.rejected == 0


def test_error_parsing_with_real_groq_messages():
    msg429 = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model "
              "`openai/gpt-oss-120b` ... on tokens per minute (TPM): Limit 8000, Used 6775, "
              "Requested 2384. Please try again in 8.6925s.', 'code': 'rate_limit_exceeded'}}")
    assert classify_error(msg429) == "rate_tokens"
    assert retry_after_seconds(msg429) == 8.6925
    assert retry_after_seconds("Please try again in 1m3.2s.") == 63.2
    assert retry_after_seconds("Please try again in 250ms.") == 0.25
    assert retry_after_seconds("nothing here", default=3) == 3
    assert classify_error("429 ... on requests per minute (RPM): Limit 30") == "rate_requests"
    assert classify_error("429 ... on tokens per day (TPD): Limit 200000") == "daily"
    assert classify_error("Error code: 400 - tool call validation failed: ... 'json'") == "other"
    # the number in the user's real log: (6775 + 2384 - 8000) / (8000/60) = 8.6925
    assert abs((6775 + 2384 - 8000) / (8000 / 60) - 8.6925) < 1e-3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)