"""
End-to-end API test with a FAKE Groq (no network / API key).
Runs the real app, real cache, real scoring code in a local server.

    pip install uvicorn httpx          (if not installed)
    python tests/test_api_flow.py
"""
import io, os, sys, threading, time, types, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
real_sleep = time.sleep

def stub(name, **a):
    m = types.ModuleType(name); m.__dict__.update(a); sys.modules[name] = m; return m
async def _noop(*a, **k): pass

# ---- fake infrastructure (db, auth, langchain/Groq)
from fastapi import APIRouter
stub("database_service.database", connect_database=_noop, close_database=_noop)
stub("routes.auth_routes", router=APIRouter())
async def fake_user(): return {"sub": "1", "email": "t@t.com"}
stub("database_service.authentication.auth_dependency", get_current_user=fake_user)
stub("database_service.session_sync", sync_session_to_database=_noop, reset_database_session=_noop)
stub("processing.pdf_utils", extract_text_from_document=lambda name, b: b.decode(),
     extract_text_from_pdf=lambda b: b.decode())

class Msg:
    def __init__(self, content): self.content = content
sys.modules["langchain_core"] = types.ModuleType("langchain_core")
m = types.ModuleType("langchain_core.messages"); m.SystemMessage = m.HumanMessage = Msg
sys.modules["langchain_core.messages"] = m

JD_SKILLS = ["Python", "SQL", "Docker", "Kubernetes", "AWS", "Git", "Testing", "APIs",
             "Bachelors/Masters degree from premier institute",
             "Work experience in premier company in decent job role"]
class FakeGroq:
    scoring = []      # one entry per Groq scoring call: list of criteria asked
    jd_calls = 0
    delay = 0.15
    class Reply(Msg): usage_metadata = None
    class JDRes: skills = JD_SKILLS
    @classmethod
    def score(cls, cv, crit): return float((sum(map(ord, crit)) + len(cv)) % 11)
    def invoke(self, messages):
        user = messages[1].content
        real_sleep(self.delay)
        if "CV full text:" not in user:
            FakeGroq.jd_calls += 1
            return FakeGroq.JDRes()
        cv = user.split("```text\n")[1].split("\n```")[0]
        if "FAILME" in cv: raise RuntimeError("boom")
        task = user.split("criteria:\n")[1].split("\n\nReply")[0]
        crits = [l.split(". ", 1)[1] for l in task.splitlines()]
        FakeGroq.scoring.append(crits)
        import json
        return FakeGroq.Reply(json.dumps({"scores": [self.score(cv, c) for c in crits]}))
class ChatGroq:
    def __init__(self, **kw): self.kw = kw
    def bind(self, **kw): return FakeGroq()
    def with_structured_output(self, schema): return FakeGroq()
g = types.ModuleType("langchain_groq"); g.ChatGroq = ChatGroq; sys.modules["langchain_groq"] = g

import llm_service.llm as L, llm_service.rate_limiter as R
L.time = types.SimpleNamespace(time=time.time, sleep=lambda s: None)       # no real backoff waits
R._limiters[L.MODEL_NAME] = R.RateLimiter(10**7, 10**5)                     # limiter out of the way here
import app as A, uvicorn, httpx
from session_service.current_session import current_session as cs

server = uvicorn.Server(uvicorn.Config(A.app, host="127.0.0.1", port=8766, log_level="error"))
threading.Thread(target=server.run, daemon=True).start(); time.sleep(1.5)
c = httpx.Client(base_url="http://127.0.0.1:8766", timeout=30)

def zipped(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, t in files.items(): z.writestr(n, t)
    return b.getvalue()
def wait_done():
    while c.get("/status").json()["processing"]: real_sleep(0.05)
    return c.get("/status").json()
def rows(): return c.get("/results").json()["rows"]

ALICE = "Alice Rao\nalice@mail.com | +91 98765 43210\nPython developer, 2019 - 2023\n"
BOB   = "Bob Singh\nbob@mail.com | +91 91234 56789\nJava developer, 2018 - 2022\n"
CAROL = "Carol Das\ncarol@mail.com\nSQL analyst, 2020 - 2024\n"

# ========== JD cache
r1 = c.post("/upload_jd", files={"file": ("jd.pdf", b"We need a Python developer.\n\nApply now")}).json()
assert r1["cached"] is False and r1["skills"] == JD_SKILLS and FakeGroq.jd_calls == 1
r2 = c.post("/upload_jd", files={"file": ("copy.pdf", b"we need a  PYTHON developer. apply now")}).json()
assert r2["cached"] is True and r2["skills"] == JD_SKILLS and FakeGroq.jd_calls == 1
print("OK  same JD (different spacing/case/file name) -> criteria from cache, 1 Groq call total")

# ========== live batch + identity by CONTENT
t0 = time.time()
r = c.post("/upload_cv", files={"file": ("cvs.zip", zipped({"alice.pdf": ALICE, "bad.pdf": "FAILME", "carol.pdf": CAROL}))})
assert r.json()["total"] == 3 and time.time() - t0 < 1, r.text
assert c.post("/upload_cv", files={"file": ("x.pdf", b"x")}).status_code == 409
assert c.post("/criteria", json={"criterion": "new"}).status_code == 409
seen = set()
while True:
    st = c.get("/status").json(); seen.add(len(rows()))
    if not st["processing"]: break
    real_sleep(0.05)
assert {1, 2} <= seen or {0, 1, 2} <= seen, seen
assert (st["processed"], st["failed"], st["skipped"]) == (2, 1, 0), st
print("OK  background batch: results appeared live", sorted(seen), "| 1 unreadable file didn't stop the rest")

# same file NAME, different content -> both kept; same CONTENT, different name -> duplicate
c.post("/upload_cv", files={"file": ("resume.pdf", ALICE.encode())}); st = wait_done()
assert st["skipped"] == 1 and len(rows()) == 2, st                       # Alice again under another name
c.post("/upload_cv", files={"file": ("resume.pdf", BOB.encode())}); wait_done()
c.post("/upload_cv", files={"file": ("resume.pdf", CAROL.replace("Carol", "Dana").encode())}); wait_done()
names = sorted(r["cv_name"] for r in rows()); ids = {r["cv_id"] for r in rows()}
assert names == ["alice.pdf", "carol.pdf", "resume (2).pdf", "resume.pdf"], names
assert len(ids) == 4 and all("cv_text" not in r for r in rows())
print("OK  two different resumes both named resume.pdf kept ('resume (2).pdf'); same content under a new name skipped")

# ========== redaction reached storage
assert all("@" not in r.cv_text and "98765" not in r.cv_text and "XXX" in r.cv_text for r in cs.results if "alice" in r.cv_name.lower() or "Alice" in r.cv_text)

# ========== grading used the cache layout: one Groq call per distinct resume, all 10 criteria
assert len(FakeGroq.scoring) == 4 and all(x == JD_SKILLS for x in FakeGroq.scoring), FakeGroq.scoring
base_calls = len(FakeGroq.scoring)
orig = {r["cv_id"]: list(r["scores"]) for r in rows()}

# ========== REMOVE a criterion, then ADD IT BACK
removed = JD_SKILLS[2]                                              # "Docker"
assert c.delete("/criteria/2").status_code == 200
assert len(rows()[0]["scores"]) == 9
r = c.post("/criteria", json={"criterion": removed}); d = r.json()
assert r.status_code == 200 and (d["reused"], d["evaluated"]) == (4, 0), d
assert len(FakeGroq.scoring) == base_calls                          # ZERO Groq calls
assert d["skills"][-1] == removed
for row in d["rows"]:
    assert row["scores"][-1] == orig[row["cv_id"]][2]               # exactly the original Docker score
print("OK  removed criterion added back -> 4/4 scores reused from cache, 0 Groq calls")

# ========== a NEW resume uploaded while the criterion was missing: only it is evaluated
assert c.delete(f"/criteria/{len(JD_SKILLS) - 1}").status_code == 200        # remove it again (last column)
EVE = "Eve Roy\neve@mail.com\nDevOps, Docker and Kubernetes, 2021 - 2024\n"
c.post("/upload_cv", files={"file": ("eve.pdf", EVE.encode())}); wait_done()
assert FakeGroq.scoring[-1] == JD_SKILLS[:-1] + [] or len(FakeGroq.scoring[-1]) == 9    # graded on the 9 current criteria
before = len(FakeGroq.scoring)
d = c.post("/criteria", json={"criterion": removed}).json()
assert (d["reused"], d["evaluated"]) == (4, 1), d                    # 4 old resumes cached, Eve evaluated
assert len(FakeGroq.scoring) == before + 1 and FakeGroq.scoring[-1] == [removed]
print("OK  partial reuse: 4 cached + 1 new resume sent to Groq (only that criterion, only that resume)")

# ========== brand-new criterion -> everyone evaluated; unchanged re-edit reuses cache
before = len(FakeGroq.scoring)
d = c.post("/criteria", json={"criterion": "Leadership"}).json()
assert (d["reused"], d["evaluated"]) == (0, 5) and len(FakeGroq.scoring) == before + 5
c.post("/criteria", json={"criterion": "Mentoring", "index": 10})     # change it ...
d = c.post("/criteria", json={"criterion": "Leadership", "index": 10}).json()   # ... and change it back
assert (d["reused"], d["evaluated"]) == (5, 0), d
print("OK  new criterion evaluates all; changing a criterion back reuses its old scores")

# ========== validation, atomic failure, legacy rows, weighted download
assert c.post("/criteria", json={"criterion": "python"}).status_code == 409            # duplicate (case-insens.)
assert c.post("/criteria", json={"criterion": "  "}).status_code == 400
assert c.post("/criteria", json={"criterion": "x", "index": 99}).status_code == 400
cs.results.append(type(cs.results[0])(cv_name="fail.pdf", scores=[1]*len(cs.skills), total_score=1, cv_text="FAILME again"))
snapshot = ([list(r.scores) for r in cs.results], list(cs.skills))
assert c.post("/criteria", json={"criterion": "Brand new thing"}).status_code == 502
assert ([list(r.scores) for r in cs.results], list(cs.skills)) == snapshot
cs.results.pop()
cs.results[0].cv_text = ""
assert c.post("/criteria", json={"criterion": "Brand new thing"}).status_code == 409
print("OK  validation, atomic failure (nothing changed), legacy rows -> clear errors")

# ========== new JD / reset cancels a running batch
c.post("/upload_jd", files={"file": ("jd3.pdf", b"another jd entirely")})
c.post("/upload_cv", files={"file": ("many.zip", zipped({f"n{i}.pdf": f"Person {i}\nSkill {i}" for i in range(6)}))})
real_sleep(0.4); c.post("/reset"); real_sleep(1.5)
st = c.get("/status").json()
assert st["processing"] is False and len(cs.results) == 0, (st, len(cs.results))
print("OK  reset during a running batch: stale results discarded")
server.should_exit = True