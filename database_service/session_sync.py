"""
Saving / loading ONE user's session. Everything is keyed by user, so users can
never see or overwrite each other's data.
"""

import queue_service.jobs as queue_jobs
from  models.app_models import ResumeResult
from  database_service.session_repository import SessionRepository


def _meta(session) -> dict:
    return {
        "jd_name": session.jd_name,
        "jd_text": session.jd_text,
        "skills": list(session.skills),
        "batch_id": session.batch_id,
        "skipped": session.status.skipped,
    }


def _row(r) -> dict:
    return {
        "cv_id": r.cv_id,
        "cv_name": r.cv_name,
        "scores": list(r.scores),
        "total_score": r.total_score,
        "cv_text": r.cv_text,
        "edu_note": r.edu_note,
    }


async def persist_session(session, meta: bool = True):
    """Save the changed resumes (one document each) and, optionally, the small session record."""

    async with session._persist_lock:

        ids = set(session.dirty_ids)
        rows = [_row(r) for r in session.results if r.cv_id in ids]     # keeps leaderboard order

        if meta:
            await SessionRepository.save_meta(session.email, _meta(session))

        if rows:
            await SessionRepository.upsert_resumes(session.user_id, rows)

        session.dirty_ids -= ids       # only after a successful save


async def reset_session_data(session):
    """Wipe this user's saved session and resumes."""

    async with session._persist_lock:
        await SessionRepository.delete_resumes(session.user_id)
        await SessionRepository.save_meta(session.email, {
            "jd_name": "", "jd_text": "", "skills": [], "batch_id": "", "skipped": 0,
        })
        session.dirty_ids.clear()


async def load_session(session):
    """Fill `session` (a fresh CurrentSession with user_id/email) from the database."""

    meta = await SessionRepository.load_meta(session.email) or {}

    session.jd_name = meta.get("jd_name", "")
    session.jd_text = meta.get("jd_text", "")
    session.skills = list(meta.get("skills", []))
    session.batch_id = meta.get("batch_id", "")

    docs = await SessionRepository.load_resumes(session.user_id)

    if docs:
        session.results = [
            ResumeResult(cv_id=d["cv_id"], cv_name=d["cv_name"], scores=d["scores"],
                         total_score=d["total_score"], cv_text=d.get("cv_text", ""),
                         edu_note=d.get("edu_note", ""))
            for d in docs
        ]

    elif meta.get("results"):
        # one-time migration of the old format (results embedded in the user document)
        session.results = [
            ResumeResult(cv_name=r["cv_name"], scores=r["scores"],
                         total_score=r["total_score"], cv_text=r.get("cv_text", ""))
            for r in meta["results"]
        ]
        session.dirty_ids = {r.cv_id for r in session.results}
        await persist_session(session, meta=True)          # new format + drops the embedded copy

    # progress: resumes still waiting in the queue after a restart?
    counts = {}
    if queue_jobs.job_queue is not None and session.batch_id:
        counts = await queue_jobs.job_queue.summary(session.user_id, session.batch_id)

    active = counts.get("queued", 0) + counts.get("running", 0) + counts.get("paused", 0)

    status = session.status
    status.skipped = meta.get("skipped", 0)

    if active:
        status.processing = True
        status.processed = counts.get("done", 0)
        status.failed = counts.get("dead", 0)
        status.total = sum(counts.values()) + status.skipped
        status.user_paused = counts.get("paused", 0) > 0      # a scan paused before a restart stays paused
        session.ingest_done = True
    else:
        status.processing = False
        status.processed = status.total = len(session.results)
