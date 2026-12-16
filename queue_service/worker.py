"""
Queue worker: takes jobs one at a time and grades them.

* The Groq rate limiter (llm_service/rate_limiter.py) is the single throttle:
  the worker simply asks it for room before every call, so there is no
  thundering herd of retries.
* A failed job is retried LATER (30 s, 60 s, 120 s ...) instead of blocking the
  worker, and ends in the "dead" state after QUEUE_MAX_ATTEMPTS.
* If Groq's DAILY limit is reached the whole queue pauses (jobs stay queued and
  nothing is lost) and resumes by itself.
* Idle cost on the free MongoDB tier is about one query per QUEUE_POLL_SECONDS;
  new work wakes the worker instantly (no waiting for the next poll).
"""

import asyncio
import logging
import os
import time
import uuid

import queue_service.jobs as qj
from  grading import pipeline
from  llm_service.rate_limiter import DailyQuotaExceeded
from  models.app_models import ResumeResult
from  processing.file_store import file_store
from  processing.fingerprint import jd_doc_id, scoped_id
from  rag.service import index_document_async, sweep_async, user_prefix
from  session_service.session_manager import sessions
from  database_service.session_sync import persist_session

WORKERS = int(os.getenv("QUEUE_WORKERS", "2"))
IDLE_POLL_SECONDS = float(os.getenv("QUEUE_POLL_SECONDS", "5"))
RETRY_BASE_SECONDS = float(os.getenv("QUEUE_RETRY_BASE_SECONDS", "30"))
QUOTA_PAUSE_SECONDS = float(os.getenv("QUEUE_QUOTA_PAUSE_SECONDS", "3600"))
JANITOR_SECONDS = 60


def _unique_display_name(session, filename: str) -> str:
    """Different resumes may share a file name: show 'name (2).pdf' for the later one."""

    taken = {r.cv_name for r in session.results}

    if filename not in taken:
        return filename

    stem, ext = os.path.splitext(filename)
    k = 2

    while f"{stem} ({k}){ext}" in taken:
        k += 1

    return f"{stem} ({k}){ext}"


class QueueWorker:

    def __init__(self, concurrency: int = WORKERS):
        self.concurrency = concurrency
        self._wake = asyncio.Event()
        self._tasks = []
        self._running = False
        self.paused_until = 0.0
        self.pause_reason = ""

    # ------------------------------------------------------------ control
    def wake(self):
        self._wake.set()

    def is_paused(self) -> bool:
        return time.time() < self.paused_until

    async def start(self):
        self._running = True
        self._tasks = [asyncio.create_task(self._loop(i)) for i in range(self.concurrency)]
        self._tasks.append(asyncio.create_task(self._janitor()))

    async def stop(self):
        self._running = False
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def _wait_for_work(self):
        try:
            await asyncio.wait_for(self._wake.wait(), IDLE_POLL_SECONDS)
        except asyncio.TimeoutError:
            pass

    async def _loop(self, n: int):

        worker_id = f"{os.getpid()}-{n}-{uuid.uuid4().hex[:6]}"

        while self._running:
            try:
                if self.is_paused():
                    await asyncio.sleep(min(max(self.paused_until - time.time(), 0.1), IDLE_POLL_SECONDS))
                    continue

                self._wake.clear()
                job = await qj.job_queue.claim(worker_id)

                if job is None:
                    await self._wait_for_work()
                    continue

                await self._process(job)

            except asyncio.CancelledError:
                raise
            except Exception:
                logging.exception("Queue worker error")
                await asyncio.sleep(2)

    async def _janitor(self):
        while self._running:
            await asyncio.sleep(JANITOR_SECONDS)
            try:
                await sessions.evict_idle(qj.job_queue)
            except Exception:
                logging.exception("Session cleanup failed")

    # ------------------------------------------------------------ one job
    async def _process(self, job: dict):

        queue = qj.job_queue
        uid = job["user_id"]
        session = await sessions.get(uid, job.get("email", ""))

        if session.batch_id != job["batch_id"]:       # user started a new JD / reset
            await queue.discard(job)
            return

        if session.status.user_paused:                # claimed an instant before the user pressed "Pause scan"
            await queue.hold(job)
            return

        if job["attempts"] > job["max_attempts"]:     # taken over after crashes too many times
            if await queue.fail(job, "Too many attempts", 0) == "dead":
                session.status.failed += 1
                await self.after_job(session)
            return

        try:
            graded = await asyncio.to_thread(
                pipeline.grade_resume, job["text"], job["skills"], uid
            )

        except DailyQuotaExceeded as exc:
            # nothing is lost: the job goes back and the whole queue waits
            await queue.release(job, delay=QUOTA_PAUSE_SECONDS)
            self.paused_until = time.time() + QUOTA_PAUSE_SECONDS
            self.pause_reason = str(exc)
            logging.warning("Queue paused for %ds: %s", QUOTA_PAUSE_SECONDS, exc)
            return

        except Exception as exc:
            delay = RETRY_BASE_SECONDS * (2 ** (job["attempts"] - 1))
            logging.warning("Job %s failed (attempt %d): %s", job["_id"], job["attempts"], exc)

            if await queue.fail(job, exc, delay) == "dead":
                if session.batch_id == job["batch_id"]:
                    session.status.failed += 1
                    await self.after_job(session)
            return

        await self._apply_result(session, job, graded)
        await queue.complete(job)
        await self.after_job(session)

    async def _apply_result(self, session, job, graded):

        if session.batch_id != job["batch_id"]:
            return

        if any(r.cv_id == job["cv_id"] for r in session.results):   # e.g. job re-run after a crash
            session.status.skipped += 1
            return

        result = ResumeResult(
            cv_id=job["cv_id"],
            cv_name=_unique_display_name(session, job["name"]),
            scores=graded.scores,
            total_score=graded.total,
            cv_text=job["text"],
            edu_note=graded.edu_note,
        )

        session.results.append(result)               # visible to the live leaderboard at once
        session.dirty_ids.add(result.cv_id)
        session.status.processed += 1

        index_document_async(session.user_id, result.cv_id, "cv", result.cv_name, result.cv_text)

        try:
            await persist_session(session, meta=False)      # one small document
        except Exception:
            logging.exception("Could not save a result yet (will retry with the next save)")

    # ------------------------------------------------------------ batch end
    async def after_job(self, session):
        """Finish the batch once every resume has been graded, failed or skipped."""

        s = session.status

        if s.processing and session.ingest_done and s.processed + s.failed + s.skipped >= s.total:
            await self.finalize(session)

    async def finalize(self, session):

        s = session.status

        if not s.processing:
            return

        s.processing = False                       # first, so no second caller repeats this
        s.user_paused = False

        uid = session.user_id
        keep = {r.cv_id for r in session.results}
        keep.add(jd_doc_id(session.jd_text))

        # mark & sweep: vectors/files of resumes that are no longer on the leaderboard are freed
        sweep_async(uid, keep)
        file_store.keep_only(
            {scoped_id(uid, k) for k in keep} | {scoped_id(uid, "jd")},
            prefix=user_prefix(uid),
        )

        try:
            await persist_session(session, meta=True)
        except Exception:
            logging.exception("Could not save the session")


worker = QueueWorker()
