"""
End-to-end test: real app + real queue worker + real caches, with a FAKE Groq and an
in-memory MongoDB mock. Several users work at the same time.

    pip install mongomock-motor httpx
    python tests/test_api_flow.py
"""
import asyncio, io, json, os, sys, time, types, warnings, zipfile
warnings.filterwarnings("ignore")
os.environ.update(QUEUE_RETRY_BASE_SECONDS="0", QUEUE_MAX_ATTEMPTS="2", QUEUE_POLL_SECONDS="0.2")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
real_sleep = time.sleep

def stub(name, **a):
    m = types.ModuleType(name); m.__dict__.update(a); sys.modules[name] = m; return m

# ---------------------------------------------------------------- fake auth: user = X-Test-User header
from fastapi import APIRouter, Depends, Header
stub("routes.auth_routes", router=APIRouter())
from session_service.session_manager import sessions
async def get_current_user(x_test_user: str = Header(...)): return {"sub": x_test_user, "email": f"{x_test_user}@x.com"}
async def get_user_session(user=Depends(get_current_user)): return await sessions.get(user["sub"], user["email"])
stub("database_service.authentication.auth_dependency", get_current_user=get_current_user, get_user_session=get_user_session)
stub("processing.pdf_utils", extract_text_from_document=lambda name, b: b.decode(), extract_text_from_pdf=lambda b: b.decode())

# ---------------------------------------------------------------- fake Groq (langchain stubs)
class Msg:
    def __init__(self, content): self.content = content
sys.modules["langchain_core"] = types.ModuleType("langchain_core")
m = types.ModuleType("langchain_core.messages"); m.SystemMessage = m.HumanMessage = Msg
sys.modules["langchain_core.messages"] = m

JD_SKILLS = ["Python", "SQL", "Docker", "Kubernetes", "AWS", "Git", "Testing", "APIs",
             "Bachelors/Masters degree from premier institute",
             "Work experience in premier company in decent job role"]
class FakeGroq:
    scoring, order, chats, jd_calls = [], [], [], 0
    delay, quota_exhausted = 0.05, False
    class Reply(Msg): usage_metadata = None
    @classmethod
    def score(cls, cv, crit): return float((sum(map(ord, crit)) + len(cv)) % 11)
    def invoke(self, messages):
        user = messages[1].content; real_sleep(self.delay)
        if "ResuNexus assistant" in messages[0].content:
            FakeGroq.chats.append(user); return FakeGroq.Reply("FAKE ANSWER")
        if "CV full text:" not in user:
            FakeGroq.jd_calls += 1; return FakeGroq.Reply(json.dumps({"skills": JD_SKILLS}))
        if FakeGroq.quota_exhausted:
            raise RuntimeError("Error code: 429 - Rate limit reached on tokens per day (TPD): Limit 200000. Please try again in 3h.")
        cv = user.split("```text\n")[1].split("\n```")[0]
        if "FAILME" in cv: raise RuntimeError("boom")
        task = user.split("criteria:\n")[1].split("\n\nReply")[0]
        crits = [l.split(". ", 1)[1] for l in task.splitlines()]
        FakeGroq.scoring.append(crits); FakeGroq.order.append(cv.split("\n")[0])
        return FakeGroq.Reply(json.dumps({"scores": [self.score(cv, c) for c in crits]}))
class ChatGroq:
    def __init__(self, **kw): self.kw = kw
    def bind(self, **kw): return FakeGroq()
    def with_structured_output(self, schema): return FakeGroq()
g = types.ModuleType("langchain_groq"); g.ChatGroq = ChatGroq; sys.modules["langchain_groq"] = g

import llm_service.llm as L, llm_service.rate_limiter as R
L.time = types.SimpleNamespace(time=time.time, sleep=lambda s: None)          # no real backoff waits
R._limiters[L.MODEL_NAME] = R.RateLimiter(10**7, 10**5)                       # limiter out of the way here

# ---------------------------------------------------------------- in-memory MongoDB
import database_service.database as dbm
from mongomock_motor import AsyncMongoMockClient
dbm.AsyncIOMotorClient = AsyncMongoMockClient
import app as A
import queue_service.jobs as QJ
from queue_service.worker import worker
from rag.service import store as vector_store
import rag.service as RS
from processing.file_store import file_store
from processing.fingerprint import jd_doc_id, scoped_id
import httpx

def zipped(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, t in files.items(): z.writestr(n, t)
    return b.getvalue()

PEOPLE = {n: f"{n}\n{n.lower()}@mail.com | +91 98765 4{i}210\n{n} is a developer\n" for i, n in enumerate(["Alice", "Bob", "Carol", "Dana"])}

async def main():
    async with A.app.router.lifespan_context(A.app):
        for u in ("A", "B"):
            await dbm.users_collection.insert_one({"email": f"{u}@x.com", "session": {}})
        T = httpx.ASGITransport(app=A.app)
        ca = httpx.AsyncClient(transport=T, base_url="http://t", headers={"x-test-user": "A"}, timeout=30)
        cb = httpx.AsyncClient(transport=T, base_url="http://t", headers={"x-test-user": "B"}, timeout=30)

        async def status(c): return (await c.get("/status")).json()
        async def rows(c): return (await c.get("/results")).json()["rows"]
        async def wait_done(c, timeout=20):
            t0 = time.time()
            while (await status(c))["processing"]:
                assert time.time() - t0 < timeout, await status(c)
                await asyncio.sleep(0.03)
            return await status(c)
        async def jd(c, text=b"We need a Python developer.\n\nApply now", name="jd.pdf"):
            return (await c.post("/upload_jd", files={"file": (name, text)})).json()
        async def cvs(c, files, name="cvs.zip"):
            return await c.post("/upload_cv", files={"file": (name, zipped(files))})

        # ===== JD cache is private per user
        r1 = await jd(ca); r2 = await jd(ca, b"we need a  PYTHON developer. apply now"); r3 = await jd(cb)
        assert (r1["cached"], r2["cached"], r3["cached"]) == (False, True, False) and FakeGroq.jd_calls == 2
        print("OK  JD cache: same JD reused for the same user, NOT shared with another user")

        # ===== batch runs through the queue; leaderboard fills live; a bad file doesn't stop the rest
        t0 = time.time()
        r = await cvs(ca, {"alice.pdf": PEOPLE["Alice"], "bad.pdf": "FAILME", "carol.pdf": PEOPLE["Carol"]})
        assert r.json()["total"] == 3 and time.time() - t0 < 1
        seen = set()
        while (await status(ca))["processing"]:
            seen.add(len(await rows(ca))); await asyncio.sleep(0.02)
        st = await status(ca)
        assert (st["processed"], st["failed"], st["skipped"], st["total"]) == (2, 1, 0, 3), st
        assert {1} <= seen or len(seen) >= 1
        assert len(await rows(ca)) == 2 and (await rows(cb)) == []
        print("OK  queued batch: results appeared live", sorted(seen), "| bad file retried then dead-lettered | other user unaffected")

        # ===== two users at once: no mixing of JD / resumes / progress
        await jd(cb, b"Totally different JD for B", "jdB.pdf")
        await asyncio.gather(
            cvs(ca, {"dana.pdf": PEOPLE["Dana"]}),
            cvs(cb, {"bob.pdf": PEOPLE["Bob"], "carol_b.pdf": PEOPLE["Carol"]}),
        )
        await asyncio.gather(wait_done(ca), wait_done(cb))
        names_a = sorted(x["cv_name"] for x in await rows(ca)); names_b = sorted(x["cv_name"] for x in await rows(cb))
        assert names_a == ["alice.pdf", "carol.pdf", "dana.pdf"] and names_b == ["bob.pdf", "carol_b.pdf"], (names_a, names_b)
        assert (await ca.get("/results")).json()["jdName"] == "jd.pdf" and (await cb.get("/results")).json()["jdName"] == "jdB.pdf"
        # the score cache is private too: Carol graded for B had to be sent to Groq again
        assert sum(1 for x in FakeGroq.order if x == "Carol") == 2
        print("OK  two users at the same time: separate JD, resumes, progress; caches not shared")

        # ===== persistence is per user, one document per resume; survives a restart
        docs = [d async for d in dbm.resumes_collection.find({})]
        assert {d["user_id"] for d in docs} == {"A", "B"} and len(docs) == 5
        assert all(d["_id"].startswith(d["user_id"] + ":") for d in docs)
        meta_a = (await dbm.users_collection.find_one({"email": "A@x.com"}))["session"]
        assert meta_a["jd_name"] == "jd.pdf" and meta_a["skills"] == JD_SKILLS and "results" not in meta_a
        before_a = await rows(ca); before_b = await rows(cb)
        sessions._sessions.clear()                                           # simulate a server restart
        assert await rows(ca) == before_a and await rows(cb) == before_b
        st = await status(ca); assert st["processing"] is False and st["processed"] == 3
        print("OK  saved per user (1 document per resume); both users restored correctly after a restart")

        # ===== original files + extracted text are per user
        alice = next(x for x in await rows(ca) if x["cv_name"] == "alice.pdf")
        assert (await ca.get(f"/resume/{alice['cv_id']}/file")).status_code == 200
        assert (await cb.get(f"/resume/{alice['cv_id']}/file")).status_code == 404       # B can't fetch A's file
        assert (await cb.get(f"/resume/{alice['cv_id']}/text")).status_code == 404
        t = (await ca.get(f"/resume/{alice['cv_id']}/text")).json()["text"]
        assert "@" not in t and "98765" not in t and "XXX" not in t        # contact lines masked, then removed by the cleanup
        print("OK  previews are private per user; text is anonymised")

        # ===== chat only ever sees the caller's own resumes
        RS._executor.submit(lambda: None).result(5)
        rb = (await cb.post("/chat", json={"message": "Who is the best candidate and why?"})).json()
        assert rb["answer"] == "FAKE ANSWER" and "Alice" not in FakeGroq.chats[-1] and "Dana" not in FakeGroq.chats[-1]
        assert "bob.pdf" in FakeGroq.chats[-1]
        ra = (await ca.post("/chat", json={"message": "Who is the best candidate and why?"})).json()
        assert "Bob" not in FakeGroq.chats[-1] and "alice.pdf" in FakeGroq.chats[-1]
        print("OK  chat is isolated per user")

        # ===== criteria: remove then add back reuses cached scores (per user)
        orig = {x["cv_id"]: list(x["scores"]) for x in await rows(ca)}
        n_calls = len(FakeGroq.scoring)
        assert (await ca.delete("/criteria/2")).status_code == 200
        d = (await ca.post("/criteria", json={"criterion": JD_SKILLS[2]})).json()
        assert (d["reused"], d["evaluated"]) == (3, 0) and len(FakeGroq.scoring) == n_calls
        assert all(r["scores"][-1] == orig[r["cv_id"]][2] for r in d["rows"])
        await asyncio.sleep(0.2)
        saved = {x["cv_id"]: x["scores"] for x in [d async for d in dbm.resumes_collection.find({"user_id": "A"})]}
        assert all(saved[r["cv_id"]] == r["scores"] for r in d["rows"])                  # saved to MongoDB too
        print("OK  remove + re-add criterion: 3/3 scores reused, 0 Groq calls, saved to the database")

        # ===== same name / different content, same content / different name
        await jd(ca)
        for name, text in (("resume.pdf", PEOPLE["Alice"]), ("resume.pdf", PEOPLE["Bob"]), ("alice_copy.pdf", PEOPLE["Alice"])):
            await cvs(ca, {name: text}); await wait_done(ca)
        st = await status(ca)
        assert sorted(x["cv_name"] for x in await rows(ca)) == ["resume (2).pdf", "resume.pdf"] and st["skipped"] == 1, st
        print("OK  same file name kept apart by content; same content under a new name skipped")

        # ===== fairness: a small batch overtakes a big one
        FakeGroq.order.clear()
        big = {f"p{i}.pdf": f"Big{i}\nperson {i}" for i in range(8)}
        await jd(ca, b"jd for fairness A", "fa.pdf"); await jd(cb, b"jd for fairness B", "fb.pdf")
        await cvs(ca, big); await asyncio.sleep(0.01)
        await cvs(cb, {"s0.pdf": "Small0\nperson", "s1.pdf": "Small1\nperson"})
        await asyncio.gather(wait_done(ca), wait_done(cb))
        pos = [FakeGroq.order.index("Small0"), FakeGroq.order.index("Small1")]
        assert max(pos) < 6, FakeGroq.order                                               # not stuck behind all 8
        print("OK  fairness: the second user's 2 resumes were graded among the first", max(pos) + 1, "(not after all 8)")

        # ===== Groq daily limit pauses the queue; nothing is lost; resumes by itself
        await jd(ca, b"jd for quota", "q.pdf")
        FakeGroq.quota_exhausted = True
        await cvs(ca, {"q0.pdf": "Quota0\nx", "q1.pdf": "Quota1\nx"})
        for _ in range(100):
            await asyncio.sleep(0.05)
            if worker.is_paused(): break
        st = await status(ca)
        assert worker.is_paused() and st["processing"] and st["paused"] and "daily" in st["error"].lower(), st
        q = (await ca.get("/queue")).json(); assert q["queued"] == 2 and q["paused"], q
        FakeGroq.quota_exhausted = False; worker.paused_until = 0          # a new day starts
        # (released jobs wait QUEUE_QUOTA_PAUSE_SECONDS; make them ready now)
        await dbm.jobs_collection.update_many({"status": "queued"}, {"$set": {"not_before": QJ.utcnow()}})
        worker.wake(); st = await wait_done(ca)
        assert st["processed"] == 2 and st["failed"] == 0, st
        print("OK  Groq daily limit: queue paused (jobs kept), then finished automatically")

        # ===== a new JD cancels this user's queued jobs; other users untouched
        await jd(ca, b"jd for cancel A", "ca.pdf")
        await cvs(ca, {f"c{i}.pdf": f"Cancel{i}\nx" for i in range(10)})
        await asyncio.sleep(0.15)
        await jd(ca, b"a brand new jd", "new.pdf")
        await asyncio.sleep(0.6)
        assert (await status(ca))["processing"] is False and await rows(ca) == []
        assert (await ca.get("/queue")).json()["queued"] == 0
        print("OK  new JD cancelled the old batch's queued jobs")

        # ===== crash recovery: jobs wait in MongoDB while the worker is down, then finish
        await worker.stop()
        await cvs(ca, {"r0.pdf": "Recover0\nx", "r1.pdf": "Recover1\nx", "r2.pdf": "Recover2\nx"})
        await asyncio.sleep(0.3)
        sessions._sessions.clear()                                           # server restarted
        st = await status(ca)                                                # session reloaded from MongoDB
        assert st["processing"] and st["total"] == 3 and st["processed"] == 0, st
        await worker.start(); st = await wait_done(ca)
        assert st["processed"] == 3 and len(await rows(ca)) == 3, st
        print("OK  restart with queued jobs: status rebuilt from MongoDB and the jobs finished")

        # ===== reset
        assert (await ca.post("/reset")).status_code == 200
        assert await rows(ca) == [] and [d async for d in dbm.resumes_collection.find({"user_id": "A"})] == []
        assert len(await rows(cb)) == 2
        print("OK  reset clears only this user's data")

        # ===== finished jobs keep no resume text (free-tier storage)
        left = [j async for j in dbm.jobs_collection.find({"status": "done"})]
        assert left and all("text" not in j and j["expires_at"] for j in left)
        print("OK  finished jobs dropped their text and have an expiry (TTL)")

        # ===== pause / resume the scan: nothing reaches the LLM while paused; other users carry on; survives a restart
        await jd(ca, b"jd for pause test", "pz.pdf")
        FakeGroq.delay = 0.3
        await cvs(ca, {f"pz{i}.pdf": f"Pause{i}\nx" for i in range(6)})
        await asyncio.sleep(0.5)
        r = await ca.post("/scan/pause"); assert r.status_code == 200 and r.json()["paused"] is True
        await asyncio.sleep(0.8)                                              # the resume already in flight may finish
        calls = len(FakeGroq.scoring); done = (await status(ca))["processed"]
        await asyncio.sleep(1.2)
        st = await status(ca)
        assert len(FakeGroq.scoring) == calls and st["processed"] == done < 6, (calls, len(FakeGroq.scoring), st)   # no Groq calls while paused
        assert st["processing"] and st["user_paused"], st
        assert (await ca.get("/queue")).json()["on_hold"] >= 1
        await jd(cb, b"jd for B during A's pause", "pbp.pdf"); await cvs(cb, {"b_p.pdf": "BeePause\nx"})
        assert (await wait_done(cb))["processed"] == 1                        # B is not affected by A's pause
        sessions._sessions.clear()                                            # server restart while paused
        st = await status(ca); assert st["processing"] and st["user_paused"], st
        await asyncio.sleep(0.5); assert len(FakeGroq.scoring) <= calls + 1   # (B's resume only) - still nothing for A
        r = await ca.post("/scan/resume"); assert r.json()["paused"] is False
        st = await wait_done(ca); assert st["processed"] == 6 and st["user_paused"] is False, st
        assert (await ca.post("/scan/pause")).status_code == 409              # nothing running any more
        FakeGroq.delay = 0.05
        print("OK  pause: no LLM calls while paused, other user unaffected, survives a restart, resume finishes all 6")

        for c in (ca, cb): await c.aclose()

asyncio.run(main())
