import asyncio
import logging

from  processing.pdf_utils import extract_text_from_document
from  processing.privacy import redact_pii
from  llm_service.llm import score_cv_against_skills
from  llm_service.rate_limiter import DailyQuotaExceeded
from  session_service.current_session import current_session
from  models.app_models import ResumeResult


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

    scores, total = await asyncio.to_thread(
        score_cv_against_skills,
        cv_text,
        list(current_session.skills)
    )

    # The session was reset / a new JD was uploaded while we were grading.
    if current_session.generation != generation:
        return None

    result = ResumeResult(
        cv_name=filename,
        scores=scores,
        total_score=total,
        cv_text=cv_text
    )

    # appended as soon as it is graded -> visible to the live leaderboard
    current_session.results.append(result)
    current_session.processed_files.add(filename)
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