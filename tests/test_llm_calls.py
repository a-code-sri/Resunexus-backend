"""
Run from the backend folder:   python tests/test_llm_calls.py
Stubs langchain/Groq, so no network or API key is needed.
Run it on its own (not in the same pytest process as other tests) because it stubs modules.
"""
import os, sys, types, asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

class Msg:
    def __init__(self, content): self.content = content
        
sys.modules["langchain_core"] = types.ModuleType("langchain_core")
m = types.ModuleType("langchain_core.messages"); m.SystemMessage = m.HumanMessage = Msg
sys.modules["langchain_core.messages"] = m

script = []                      # what the fake Groq returns, in order
class Reply(Msg):
    def __init__(self, content, total_tokens=None):
        super().__init__(content)
        self.usage_metadata = {"total_tokens": total_tokens} if total_tokens else None
class Bound:
    def invoke(self, messages):
        item = script.pop(0)
        if isinstance(item, Exception): raise item
        return item
class ChatGroq:
    def __init__(self, **kw): self.kw = kw
    def bind(self, **kw): return Bound()
    def with_structured_output(self, schema): return Bound()
g = types.ModuleType("langchain_groq"); g.ChatGroq = ChatGroq; sys.modules["langchain_groq"] = g

import llm_service.llm as L
import llm_service.rate_limiter as R

clock = [1000.0]
def now(): return clock[0]
def sleep(s): clock[0] += s
L.time.sleep = sleep
lim = R.RateLimiter(8000, 30, safety=0.9, clock=now, sleep=sleep)
R._limiters[L.MODEL_NAME] = lim

# ChatGroq must not retry on its own (our limiter owns waiting)
assert L.llm.kw["max_retries"] == 0

# 1. the exact failure sequence from the user's log: 400 'json' tool error, then 429 w/ hint, then success
script[:] = [
    RuntimeError("Error code: 400 - tool call validation failed: attempted to call tool 'json'"),
    RuntimeError("Error code: 429 - ... tokens per minute (TPM): Limit 8000, Used 6775, Requested 2384. Please try again in 8.6925s."),
    Reply('{"score": 8}', total_tokens=1200),
]
t0 = now()
assert L.score_cv_for_criterion("cv " * 100, "Python") == 8
waited = now() - t0
assert waited >= 8.6, waited                       # honoured Groq's hint
print(f"OK  recovered from 400 + 429 after {waited:.1f}s")

# 2. real token usage reconciles the estimate (refund when the call was cheaper than estimated)
lim.tokens._tokens = lim.tokens.capacity
script[:] = [Reply('{"score": 5}', total_tokens=100)]
L.score_cv_for_criterion("x" * 7000, "Python")      # estimate ~2.6k, actual 100
assert lim.tokens.available > lim.tokens.capacity - 400
print("OK  estimate reconciled with actual usage")

# 3. daily cap -> clear error, NOT retried
script[:] = [RuntimeError("Error code: 429 - Rate limit reached ... on tokens per day (TPD): Limit 200000. Please try again in 3h2m.")]
try:
    L.score_cv_for_criterion("cv", "Python"); raise SystemExit("should have raised")
except R.DailyQuotaExceeded:
    assert script == []                            # exactly one call was made
print("OK  daily cap stops immediately with DailyQuotaExceeded")

# 4. gives up after MAX_ATTEMPTS
script[:] = [RuntimeError("Error code: 500 boom")] * L.MAX_ATTEMPTS
try: L.score_cv_for_criterion("cv", "Python"); raise SystemExit("should have raised")
except RuntimeError as e: assert "boom" in str(e) and script == []
print("OK  gives up after", L.MAX_ATTEMPTS, "attempts")

# 5. structured-output paths (score all skills / JD extraction) go through the limiter too
from models.app_models import CVScoreOutput, JDExtractionOutput
class SkillScore:
    def __init__(self, n, s): self.name, self.score = n, s
class CVRes:
    skills = [SkillScore("A", 7), SkillScore("B", 3)]; total_score = 5
class JDRes:
    skills = ["a", "b"]
before = lim.requests.available
script[:] = [CVRes()]
scores, total = L.score_cv_against_skills("cv text", ["A", "B"])
assert scores == [7, 3] and total == 5 and lim.requests.available < before + 0.01
script[:] = [JDRes()]
assert asyncio.run(L.extract_skills_from_jd("jd text")) == ["a", "b"]
print("OK  score_cv_against_skills + extract_skills_from_jd use the limiter")