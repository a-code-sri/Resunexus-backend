import asyncio
import logging
import os

from  processing.pdf_utils import extract_text_from_document
from  processing.privacy import redact_pii
from  processing.fingerprint import short_id
from  processing.file_store import file_store
from  rag.service import index_document_async
from  llm_service.llm import score_cv_against_skills
from  llm_service.rate_limiter import DailyQuotaExceeded
from  session_service.current_session import current_session
from  models.app_models import ResumeResult


class DuplicateResume(Exception):
    """The same resume content is already on the leaderboard."""


def _unique_display_name(filename: str) -> str:
    """Different resumes may share a file name: show 'name (2).pdf' for the later one."""

    taken = {r.cv_name for r in current_session.results}

    if filename not in taken:
        return filename

    stem, ext = os.path.splitext(filename)
    k = 2

    while f"{stem} ({k}){ext}" in taken:
        k += 1

    return f"{stem} ({k}){ext}"


async def process_cv(filename: str, file_bytes: bytes, generation: int):
    """Read, anonymise and grade ONE resume, then add it to the leaderboard."""

    raw_text = await asyncio.to_thread(
        extract_text_from_document, filename, file_bytes
    )

    # Privacy: strip e-mail, phone, links, ... before the text goes to the
    # LLM or is stored anywhere.
    cv_text = redact_pii(raw_text)

    if not cv_text.strip():
        raise ValueError("No readable text found in this file.")

    # Identity = content, not name. Same content (even under another name)
    # is a duplicate; same name with different content is a different resume.
    cv_id = short_id(cv_text)

    if any(r.cv_id == cv_id for r in current_session.results):
        raise DuplicateResume(filename)

    scores, total = await asyncio.to_thread(
        score_cv_against_skills,
        cv_text,
        list(current_session.skills)
    )

    # The session was reset / a new JD was uploaded while we were grading.
    if current_session.generation != generation:
        return None

    # a duplicate may have been added while we were grading (e.g. same file twice in one ZIP)
    if any(r.cv_id == cv_id for r in current_session.results):
        raise DuplicateResume(filename)

    result = ResumeResult(
        cv_name=_unique_display_name(filename),
        scores=scores,
        total_score=total,
        cv_text=cv_text,
        cv_id=cv_id,
    )

    # appended as soon as it is graded -> visible to the live leaderboard
    current_session.results.append(result)
    current_session.processed_files.add(result.cv_name)

    # Original file (for preview/download) and chatbot vectors. Both are
    # off the critical path: the vectors are built by a background worker
    # (already-indexed content is reused, not embedded again).
    file_store.put(result.cv_id, result.cv_name, file_bytes)
    index_document_async(result.cv_id, "cv", result.cv_name, cv_text)
    current_session.status.processed += 1

    return result


async def process_batch(files, generation: int):
    """
    Grade a list of (filename, bytes) one after another in the background.
    One bad file never stops the rest; progress is kept in session status.
    """

    status = current_session.status

    try:

        for filename, data in files:

            if current_session.generation != generation:
                return   # stale batch (reset / new JD)

            try:
                await process_cv(filename, data, generation)

            except DuplicateResume:
                if current_session.generation == generation:
                    status.skipped += 1

            except DailyQuotaExceeded as exc:
                status.error = str(exc)
                break

            except Exception as exc:
                logging.warning("Could not process %s: %s", filename, exc)
                if current_session.generation == generation:
                    status.failed += 1

    finally:

        if current_session.generation == generation:
            status.processing = False