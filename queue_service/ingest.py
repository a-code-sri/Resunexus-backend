"""
Turns uploaded files into queue jobs. Runs in the background right after the
upload request returns, so the user never waits for it.

Per file: read text -> mask contact details -> content fingerprint -> skip
duplicates -> remember the original for preview -> create a job. Jobs are
added in groups of 25 and the worker is woken after each group, so grading
starts while the rest of a big ZIP is still being read.
"""

import asyncio
import logging
import os
import zipfile
import queue_service.jobs as qj
from  processing.file_store import file_store
from  processing.cleanup import clean_resume_text
from  processing.fingerprint import scoped_id, short_id
from  grading import pipeline
from  processing.pdf_utils import extract_text_from_document
from  processing.privacy import redact_pii

GROUP_SIZE = 25


def _prepare(name: str, data: bytes) -> str:
    raw = redact_pii(extract_text_from_document(name, data))
    text = clean_resume_text(raw)
    pipeline.record_cleanup(len(raw), len(text))
    if not text.strip():
        raise ValueError("No readable text found in this file.")
    return text

def _iter_files(files):
    """Yield (name, bytes) one at a time from either a ZIP path or a list."""
    if isinstance(files, str):
        with zipfile.ZipFile(files) as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith((".pdf", ".docx")):
                    continue
                yield info.filename, zf.read(info)
    else:
        yield from files
async def ingest_batch(session, files, batch_id: str, worker):

    uid = session.user_id
    skills = list(session.skills)
    existing = {r.cv_id for r in session.results}
    seen, buf = set(), []

    async def flush():
        nonlocal buf
        if not buf:
            return
        group, buf = buf, []
        try:
            paused = session.status.user_paused       # files may still be read while the scan is paused;
            await qj.job_queue.enqueue(group, paused=paused)   # their jobs simply wait on hold
            if session.status.user_paused != paused:  # the user pressed pause/resume while we were inserting
                if session.status.user_paused:
                    await qj.job_queue.pause_user(uid, batch_id)
                else:
                    await qj.job_queue.resume_user(uid, batch_id)
            worker.wake()
        except Exception:
            logging.exception("Could not queue %d resumes", len(group))
            session.status.failed += len(group)
            session.status.error = "Some resumes could not be queued. Please upload them again."

    try:
        for name, data in _iter_files(files):

            if session.batch_id != batch_id:          # new JD / reset: stop
                return

            try:
                text = await asyncio.to_thread(_prepare, name, data)
            except Exception as exc:
                logging.warning("Could not read %s: %s", name, exc)
                session.status.failed += 1
                continue

            cv_id = short_id(text)

            if cv_id in existing or cv_id in seen:    # same CONTENT, whatever the file name
                session.status.skipped += 1
                continue

            seen.add(cv_id)
            file_store.put(scoped_id(uid, cv_id), name, data)

            buf.append({
                "user_id": uid, "email": session.email, "batch_id": batch_id,
                "cv_id": cv_id, "name": name, "text": text, "skills": skills,
            })

            if len(buf) >= GROUP_SIZE:
                await flush()

        await flush()

    finally:
        if isinstance(files, str) and os.path.exists(files):
            try:
                os.remove(files)
            except OSError:
                pass
        if session.batch_id == batch_id:
            session.ingest_done = True
            await worker.after_job(session)           # nothing left to grade? finish now      # nothing left to grade? finish now
