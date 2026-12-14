"""
Durable job queue stored in MongoDB (no extra service, no extra cost).

One job = grade ONE resume. A job is a small document:

    _id         "<batch_id>:<cv_id>"   -> inserting the same resume twice is a no-op
    user_id, email, batch_id, cv_id, name
    text        the anonymised resume text (dropped when the job is done)
    skills      the criteria to score (snapshot)
    status      queued -> running -> done | dead      (queued again on retry)
    attempts / max_attempts, not_before (retry time), lease_until
    slot        fairness position inside the user's own queue

How it behaves
--------------
* claim() is ONE atomic findOneAndUpdate, so two workers can never take the same job.
* A claimed job has a lease. If the worker dies, the lease expires and the job
  is picked up again (at-least-once delivery; results are idempotent).
* Fairness: jobs are served by (slot, created_at). A user's n-th pending job has
  slot n, so users take turns instead of one big batch blocking everyone.
* Finished jobs drop their text and expire by themselves (TTL index), which keeps
  the free MongoDB tier (512 MB) small.

`JobQueue` is the contract. A RabbitMQ implementation can replace
`MongoJobQueue` later without touching the worker or the API.
"""

import os
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone

from pymongo import ReturnDocument
from pymongo.errors import BulkWriteError

import database_service.database as database

MAX_ATTEMPTS = int(os.getenv("QUEUE_MAX_ATTEMPTS", "4"))
LEASE_SECONDS = float(os.getenv("QUEUE_LEASE_SECONDS", "900"))
DONE_TTL_HOURS = float(os.getenv("JOB_DONE_TTL_HOURS", "24"))
DEAD_TTL_DAYS = float(os.getenv("JOB_DEAD_TTL_DAYS", "7"))


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)   # naive UTC, as MongoDB stores it


class JobQueue(ABC):

    @abstractmethod
    async def enqueue(self, jobs: list, paused: bool = False) -> int:
        """Add jobs (dicts with user_id, email, batch_id, cv_id, name, text, skills). Returns how many were new.
        paused=True adds them on hold (the user paused the scan)."""

    @abstractmethod
    async def pause_user(self, user_id: str, batch_id: str) -> int:
        """Put this user's waiting jobs on hold: nothing of theirs reaches the LLM until resumed."""

    @abstractmethod
    async def resume_user(self, user_id: str, batch_id: str) -> int:
        """Release this user's held jobs back into the queue."""

    @abstractmethod
    async def hold(self, job: dict) -> None:
        """Put a job this worker just claimed on hold (it was claimed an instant before the user paused)."""

    @abstractmethod
    async def claim(self, worker_id: str):
        """Atomically take the next ready job (or None)."""

    @abstractmethod
    async def complete(self, job: dict) -> None:
        """Mark a claimed job as done."""

    @abstractmethod
    async def fail(self, job: dict, error: str, retry_in: float) -> str:
        """Retry later, or give up when attempts are used up. Returns the new status."""

    @abstractmethod
    async def release(self, job: dict, delay: float) -> None:
        """Put a claimed job back without counting the attempt (e.g. provider quota exhausted)."""

    @abstractmethod
    async def discard(self, job: dict) -> None:
        """Delete a claimed job that is no longer wanted (its batch was cancelled)."""

    @abstractmethod
    async def summary(self, user_id: str, batch_id: str) -> dict:
        """{status: count} for one user's batch."""

    @abstractmethod
    async def cancel_batch(self, user_id: str, batch_id: str = None) -> int:
        """Delete a user's jobs (one batch, or all of them)."""

    @abstractmethod
    async def has_active(self, user_id: str) -> bool:
        """Does this user have queued or running jobs?"""


class MongoJobQueue(JobQueue):

    def __init__(self, collection=None):
        self._col = collection

    @property
    def col(self):
        return self._col if self._col is not None else database.jobs_collection

    async def enqueue(self, jobs, paused=False):

        if not jobs:
            return 0

        now = utcnow()
        base = await self.col.count_documents(
            {"user_id": jobs[0]["user_id"], "status": {"$in": ["queued", "running"]}}
        )

        docs = []
        for i, j in enumerate(jobs):
            docs.append({
                "_id": f"{j['batch_id']}:{j['cv_id']}",
                "user_id": j["user_id"],
                "email": j.get("email", ""),
                "batch_id": j["batch_id"],
                "cv_id": j["cv_id"],
                "name": j["name"],
                "text": j["text"],
                "skills": list(j["skills"]),
                "status": "paused" if paused else "queued",
                "attempts": 0,
                "max_attempts": j.get("max_attempts", MAX_ATTEMPTS),
                "slot": base + i,
                "created_at": now,
                "not_before": now,
                "lease_until": None,
                "worker": None,
                "error": "",
                "expires_at": None,
            })

        try:
            result = await self.col.insert_many(docs, ordered=False)
            return len(result.inserted_ids)
        except BulkWriteError as exc:                 # duplicates are expected and ignored
            return exc.details.get("nInserted", 0)

    async def claim(self, worker_id):

        now = utcnow()

        return await self.col.find_one_and_update(
            {
                "$or": [
                    {"status": "queued", "not_before": {"$lte": now}},
                    {"status": "running", "lease_until": {"$lt": now}},   # worker died: take it over
                ]
            },
            {
                "$set": {
                    "status": "running",
                    "worker": worker_id,
                    "started_at": now,
                    "lease_until": now + timedelta(seconds=LEASE_SECONDS),
                },
                "$inc": {"attempts": 1},
            },
            sort=[("slot", 1), ("created_at", 1)],
            return_document=ReturnDocument.AFTER,
        )

    async def complete(self, job):

        now = utcnow()

        await self.col.update_one(
            {"_id": job["_id"], "status": "running"},
            {
                "$set": {
                    "status": "done",
                    "finished_at": now,
                    "expires_at": now + timedelta(hours=DONE_TTL_HOURS),
                    "skills": [],
                },
                "$unset": {"text": "", "lease_until": ""},
            },
        )

    async def fail(self, job, error, retry_in):

        now = utcnow()
        error = str(error)[:500]

        if job.get("attempts", 1) >= job.get("max_attempts", MAX_ATTEMPTS):
            await self.col.update_one(
                {"_id": job["_id"]},
                {
                    "$set": {
                        "status": "dead",
                        "error": error,
                        "finished_at": now,
                        "expires_at": now + timedelta(days=DEAD_TTL_DAYS),
                    },
                    "$unset": {"lease_until": ""},
                },
            )
            return "dead"

        await self.col.update_one(
            {"_id": job["_id"]},
            {
                "$set": {
                    "status": "queued",
                    "error": error,
                    "not_before": now + timedelta(seconds=retry_in),
                    "lease_until": None,
                }
            },
        )
        return "queued"

    async def release(self, job, delay):

        await self.col.update_one(
            {"_id": job["_id"]},
            {
                "$set": {
                    "status": "queued",
                    "not_before": utcnow() + timedelta(seconds=delay),
                    "lease_until": None,
                },
                "$inc": {"attempts": -1},
            },
        )

    async def discard(self, job):

        await self.col.delete_one({"_id": job["_id"]})

    async def pause_user(self, user_id, batch_id):

        result = await self.col.update_many(
            {"user_id": user_id, "batch_id": batch_id, "status": "queued"},
            {"$set": {"status": "paused"}},
        )

        return result.modified_count

    async def resume_user(self, user_id, batch_id):

        result = await self.col.update_many(
            {"user_id": user_id, "batch_id": batch_id, "status": "paused"},
            {"$set": {"status": "queued", "not_before": utcnow()}},
        )

        return result.modified_count

    async def hold(self, job):

        await self.col.update_one(
            {"_id": job["_id"], "status": "running"},
            {
                "$set": {"status": "paused", "lease_until": None},
                "$inc": {"attempts": -1},           # this try never happened
            },
        )

    async def summary(self, user_id, batch_id):

        counts = {}
        async for row in self.col.aggregate([
            {"$match": {"user_id": user_id, "batch_id": batch_id}},
            {"$group": {"_id": "$status", "n": {"$sum": 1}}},
        ]):
            counts[row["_id"]] = row["n"]

        return counts

    async def cancel_batch(self, user_id, batch_id=None):

        query = {"user_id": user_id}
        if batch_id:
            query["batch_id"] = batch_id

        result = await self.col.delete_many(query)

        return result.deleted_count

    async def has_active(self, user_id):

        return await self.col.count_documents(
            {"user_id": user_id, "status": {"$in": ["queued", "running", "paused"]}},
            limit=1,
        ) > 0


# the queue used by the app (created at startup, see app.py)
job_queue = None


def init_queue(queue=None):
    global job_queue
    job_queue = queue or MongoJobQueue()
    return job_queue
