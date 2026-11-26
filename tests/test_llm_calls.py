"""
Run from the backend folder:   python tests/test_llm_calls.py
Stubs langchain/Groq: no network or API key needed. Run it on its own
(it stubs modules, so don't mix it into one pytest process with other tests).
"""
import asyncio, os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

class Msg:
    def __init__(self, content): self.content = content
sys.modules["langchain_core"] = types.ModuleType("langchain_core")
m = types.ModuleType("langchain_core.messages"); m.SystemMessage = m.HumanMessage = Msg
sys.modules["langchain_core.messages"] = m

script, sent = [], []            # what fake Groq returns / what we sent to it
class Reply(Msg):
    def __init__(self, content, total_tokens=None, cached=None):
        super().__init__(content)
        self.usage_metadata = None
        if total_tokens:
            self.usage_metadata = {"total_tokens": total_tokens}
            if cached: self.usage_metadata["input_token_details"] = {"cache_read": cached}
class Bound:
    def invoke(self, messages):
        sent.append([x.content for x in messages])
        item = script.pop(0)
        if isinstance(item, Exception): raise item
        return item
class ChatGroq:
    def __init__(self, **kw): self.kw = kw
    def bind(self, **kw): self.bound_kw = kw; return Bound()
    def with_structured_output(self, schema): return Bound()
g = types.ModuleType("langchain_groq"); g.ChatGroq = ChatGroq; sys.modules["langchain_groq"] = g

import llm_service.llm as L
import llm_service.rate_limiter as R
import llm_service.cache as C
from session_service.current_session import current_session as cs

clock = [1000.0]
def now(): return clock[0]
def sleep(s): clock[0] += s
L.time.sleep = sleep
lim = R.RateLimiter(8000, 30, safety=0.9, clock=now, sleep=sleep)
R._limiters[L.MODEL_NAME] = lim
estimates = []
_orig_acquire = lim.acquire
lim.acquire = lambda est: (estimates.append(est), _orig_acquire(est))[1]

def fresh():
    C.score_cache.clear(); C.jd_cache.clear(); L._prefix_seen.clear()
    script.clear(); sent.clear(); estimates.clear()
    lim.tokens._tokens = lim.tokens.capacity; lim.requests._tokens = lim.requests.capacity
    cs.user_id, cs.email = "u1", "u1@x.com"

CV = "Jane Doe\nXXX | XXX\nPython developer at Acme, 2019 - 2023\n" * 40
def scores(*v): return Reply('{"scores": %s}' % list(v))

# 1. ChatGroq must not retry on its own; scoring uses JSON mode and no tools
fresh()
assert L.llm.kw["max_retries"] == 0
assert L._scoring_llm(L.MODEL_NAME) is not None
print("OK  SDK retries off; JSON-mode client")

# 2. PROMPT LAYOUT: system identical + CV first + task last, for BOTH entry points
fresh()
script[:] = [scores(7), scores(4, 9)]
L.score_cv_for_criterion(CV, "Python programming")
L.score_cv_against_skills(CV, ["Docker", "Kubernetes"])
(sys1, user1), (sys2, user2) = sent
assert sys1 == sys2 == L.SCORING_SYSTEM_PROMPT
cv_block = L._cv_block(CV)
assert user1.startswith(cv_block) and user2.startswith(cv_block)
assert user1 != user2 and user1.endswith("exactly 1 number(s), in the same order.")
shared = os.path.commonprefix([user1, user2])
assert len(shared) >= len(cv_block) and "Python programming" not in shared and "Docker" not in shared
print(f"OK  shared cacheable prefix = system + CV ({len(shared)} chars), criteria come last")

# 3. SCORE CACHE: same CV + criterion -> no second Groq call
fresh()
script[:] = [scores(7)]
assert L.score_cv_for_criterion(CV, "Python programming") == 7
assert L.score_cv_for_criterion(CV, "  python   PROGRAMMING ") == 7      # normalised criterion
assert L.score_cv_for_criterion(CV.replace("\n", "\n\n  "), "Python programming") == 7  # whitespace-insensitive CV
assert len(sent) == 1
print("OK  second lookup served from cache (1 Groq call total)")

# 4. SAME NAME, DIFFERENT CONTENT must NOT share a cache entry; same content must
fresh()
cv_a, cv_b = "Resume of Alice. Python expert. " * 30, "Resume of Bob. Java beginner. " * 30
script[:] = [scores(9), scores(2)]
assert L.score_cv_for_criterion(cv_a, "Python") == 9
assert L.score_cv_for_criterion(cv_b, "Python") == 2                      # different content -> own score
assert L.score_cv_for_criterion(cv_a, "Python") == 9 and len(sent) == 2   # no extra call
assert L.fingerprint(cv_a) != L.fingerprint(cv_b)
print("OK  identity by content: two resumes sharing a file name stay separate")

# 5. PARTIAL REUSE: only the missing criteria are sent to Groq
fresh()
script[:] = [scores(5)]
L.score_cv_for_criterion(CV, "A")
script[:] = [scores(6, 7)]
sent.clear()
res, total = L.score_cv_against_skills(CV, ["A", "B", "C"])
assert res == [5, 6, 7] and total == 6
task = sent[0][1][len(cv_block):]
assert "1. B" in task and "2. C" in task and "A" not in task.split("criteria:")[1].split("Reply")[0].replace("B","").replace("C","")
assert "exactly 2 number(s)" in task
sent.clear()
assert L.score_cv_against_skills(CV, ["A", "B", "C"])[0] == [5, 6, 7] and sent == []   # all cached -> no call
print("OK  partial miss asks Groq for the 2 missing criteria only; full hit -> zero calls")

# 6. REMOVE then RE-ADD: the original scores are still there
fresh()
script[:] = [scores(3, 8, 6)]
L.score_cv_against_skills(CV, ["X", "Y", "Z"])          # initial grading caches all three
sent.clear()
assert L.score_cv_against_skills(CV, ["X", "Z"])[0] == [3, 6] and sent == []    # Y removed: no call
assert L.lookup_cached_score(CV, "Y") == 8                                       # re-add Y: instant
assert L.score_cv_for_criterion(CV, "Y") == 8 and sent == []
print("OK  removed criterion re-added -> cached score, no Groq call")

# 7. cache is private per user, and changing the prompt version invalidates it
fresh()
script[:] = [scores(5), scores(6)]
L.score_cv_for_criterion(CV, "A")
cs.user_id = "someone-else"
assert L.lookup_cached_score(CV, "A") is None
cs.user_id = "u1"
assert L.lookup_cached_score(CV, "A") == 5
old = L.SCORE_PROMPT_VERSION; L.SCORE_PROMPT_VERSION = "score-v3"
assert L.lookup_cached_score(CV, "A") is None
L.SCORE_PROMPT_VERSION = old
print("OK  per-user scope; prompt version bump invalidates")

# 8. unparsable / wrong-length replies are retried
fresh()
script[:] = [Reply("not json"), Reply('{"scores": [1, 2]}'), scores(8)]
assert L.score_cv_for_criterion(CV, "A") == 8 and not script
print("OK  bad model output retried until valid")

# 9. Groq prompt-cache accounting: cached tokens are given back to the rate limiter
fresh()
script[:] = [Reply('{"scores": [5]}', total_tokens=2500, cached=2000)]
L.score_cv_for_criterion(CV, "A")
used_after = lim.tokens.capacity - lim.tokens.available
assert used_after < 600, used_after          # ~2500 total - 2000 cached
print(f"OK  cached prompt tokens refunded to the limiter (net use ~{used_after:.0f} tokens)")

# 10. 2nd call for the same CV is predicted to hit Groq's prefix cache -> small reservation
fresh()
script[:] = [scores(5), scores(6)]
L.score_cv_for_criterion(CV, "A"); L.score_cv_for_criterion(CV, "B")
assert estimates[0] > 1200 and estimates[1] < estimates[0] / 2, estimates
print(f"OK  rate-limit reservation: first call {estimates[0]} tokens, repeat CV {estimates[1]} tokens")

# 11. JD cache: same JD -> same criteria with no Groq call (whitespace/case-insensitive, per user)
class JDRes: skills = ["s%d" % i for i in range(10)]
fresh()
script[:] = [JDRes()]
a = asyncio.run(L.extract_skills_from_jd("We need a Python Dev.\n\nApply now"))
b = asyncio.run(L.extract_skills_from_jd("we need a  python dev. apply NOW"))
assert a == b == JDRes.skills and len(sent) == 1
b.append("mutated"); assert L.lookup_jd_skills("We need a Python Dev. Apply now") == JDRes.skills   # cache not aliased
cs.user_id = "someone-else"; assert L.lookup_jd_skills("We need a Python Dev. Apply now") is None
print("OK  same JD -> same criteria from cache (1 Groq call total)")

# 12. TTL + LRU
t = [0.0]
c = C.TTLCache(ttl=10, max_entries=2, clock=lambda: t[0])
c.set("a", 1); c.set("b", 2); c.set("c", 3)
assert c.get("a") is None and c.get("b") == 2          # LRU evicted "a"
t[0] = 11
assert c.get("b") is None and c.get("c") is None       # expired
print("OK  TTL expiry and size bound")