"""
Run from the backend folder:  python tests/test_queue.py
Tests the MongoDB job queue against an in-memory Mongo mock (mongomock-motor):
    pip install mongomock-motor
"""
import asyncio, os, sys, warnings
from datetime import timedelta
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mongomock_motor import AsyncMongoMockClient
import queue_service.jobs as Q

def new_queue():
    return Q.MongoJobQueue(AsyncMongoMockClient()["t"]["jobs"])

def jobs(user, batch, n, prefix="cv"):
    return [dict(user_id=user, email=f"{user}@x.com", batch_id=batch, cv_id=f"{prefix}{i}",
                 name=f"{prefix}{i}.pdf", text=f"text {i}", skills=["a", "b"]) for i in range(n)]

async def test_enqueue_is_idempotent():
    q = new_queue()
    assert await q.enqueue(jobs("u1", "b1", 3)) == 3
    assert await q.enqueue(jobs("u1", "b1", 3)) == 0                    # same resumes again -> nothing new
    assert await q.enqueue(jobs("u1", "b1", 5)) == 2                    # only cv3, cv4 are new
    assert await q.summary("u1", "b1") == {"queued": 5}

async def test_claim_is_exclusive_even_with_many_workers_at_once():
    q = new_queue(); await q.enqueue(jobs("u1", "b1", 6))
    got = await asyncio.gather(*[q.claim(f"w{i}") for i in range(10)])
    ids = [g["cv_id"] for g in got if g]
    assert len(ids) == 6 and len(set(ids)) == 6, ids                    # no job handed out twice
    assert all(g["status"] == "running" and g["attempts"] == 1 for g in got if g)
    assert await q.claim("w") is None

async def test_users_take_turns():
    q = new_queue()
    await q.enqueue(jobs("big", "bb", 6, "big"))                         # a big batch arrives first
    await q.enqueue(jobs("small", "sb", 2, "small"))                     # then a small one
    order = [(await q.claim("w"))["user_id"] for _ in range(8)]
    assert order[:4] == ["big", "small", "big", "small"], order          # interleaved, not 6 big first
    assert order.count("big") == 6 and order.count("small") == 2

async def test_complete_drops_text_and_expires():
    q = new_queue(); await q.enqueue(jobs("u1", "b1", 1))
    job = await q.claim("w"); await q.complete(job)
    doc = await q.col.find_one({"_id": job["_id"]})
    assert doc["status"] == "done" and "text" not in doc and doc["expires_at"] is not None
    assert await q.summary("u1", "b1") == {"done": 1} and not await q.has_active("u1")

async def test_retry_then_dead_letter():
    q = new_queue(); await q.enqueue([dict(jobs("u1", "b1", 1)[0], max_attempts=3)])
    for attempt in (1, 2):
        job = await q.claim("w"); assert job["attempts"] == attempt
        assert await q.fail(job, "boom", retry_in=60) == "queued"
        assert await q.claim("w") is None                               # not before the retry time
        await q.col.update_one({"_id": job["_id"]}, {"$set": {"not_before": Q.utcnow() - timedelta(seconds=1)}})
    job = await q.claim("w"); assert job["attempts"] == 3
    assert await q.fail(job, "boom again", retry_in=60) == "dead"
    doc = await q.col.find_one({"_id": job["_id"]})
    assert doc["status"] == "dead" and doc["error"] == "boom again" and doc["text"] == "text 0"   # kept for inspection
    assert await q.claim("w") is None and await q.summary("u1", "b1") == {"dead": 1}

async def test_release_does_not_use_up_an_attempt():
    q = new_queue(); await q.enqueue(jobs("u1", "b1", 1))
    job = await q.claim("w"); await q.release(job, delay=0)
    again = await q.claim("w"); assert again["attempts"] == 1 and again["cv_id"] == job["cv_id"]

async def test_crashed_worker_job_is_taken_over():
    q = new_queue(); await q.enqueue(jobs("u1", "b1", 1))
    job = await q.claim("w-dead")
    assert await q.claim("w2") is None                                  # lease still valid
    await q.col.update_one({"_id": job["_id"]}, {"$set": {"lease_until": Q.utcnow() - timedelta(seconds=1)}})
    taken = await q.claim("w2"); assert taken["worker"] == "w2" and taken["attempts"] == 2

async def test_cancel_and_isolation_between_users():
    q = new_queue()
    await q.enqueue(jobs("u1", "b1", 3)); await q.enqueue(jobs("u2", "b2", 2))
    assert await q.cancel_batch("u1", "b1") == 3
    assert await q.summary("u1", "b1") == {} and await q.summary("u2", "b2") == {"queued": 2}
    assert await q.has_active("u2") and not await q.has_active("u1")
    assert await q.cancel_batch("u2") == 2

async def test_pause_holds_one_users_jobs_and_resume_releases_them():
    q = new_queue()
    await q.enqueue(jobs("u1", "b1", 3)); await q.enqueue(jobs("u2", "b2", 2))
    assert await q.pause_user("u1", "b1") == 3
    claimed = [(await q.claim("w")) for _ in range(5)]
    assert [c["user_id"] for c in claimed if c] == ["u2", "u2"]                  # only the other user's jobs are served
    assert await q.claim("w") is None and await q.summary("u1", "b1") == {"paused": 3}
    assert await q.has_active("u1")                                              # paused jobs still count as work in progress
    assert await q.resume_user("u1", "b1") == 3
    assert {(await q.claim("w"))["user_id"] for _ in range(3)} == {"u1"}

async def test_jobs_added_while_paused_wait_and_a_just_claimed_job_can_be_held():
    q = new_queue()
    assert await q.enqueue(jobs("u1", "b1", 2), paused=True) == 2
    assert await q.claim("w") is None and await q.summary("u1", "b1") == {"paused": 2}
    await q.resume_user("u1", "b1")
    job = await q.claim("w"); assert job["attempts"] == 1
    await q.hold(job)                                                            # claimed an instant before the user paused
    assert await q.summary("u1", "b1") == {"paused": 1, "queued": 1}
    await q.resume_user("u1", "b1")
    again = await q.claim("w"); assert again["_id"] == job["_id"] and again["attempts"] == 1   # the held try did not count

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): asyncio.run(f()); print("OK ", n)
