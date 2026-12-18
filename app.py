import io
import os
import asyncio
import zipfile
import logging
import uuid
from io import BytesIO
import shutil
import tempfile
from dotenv import load_dotenv

from urllib.parse import quote
from fastapi.responses import Response
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi import Depends

from openpyxl import Workbook

from contextlib import asynccontextmanager

from  database_service.database import (
    connect_database,
    close_database
)

from  processing.pdf_utils import extract_text_from_document
from  llm_service.llm import (
    extract_skills_from_jd,
    lookup_jd_skills,
)
from  llm_service.rate_limiter import DailyQuotaExceeded
from  models.app_models import CriterionRequest, ProcessingStatus, ChatRequest
from  queue_service.ingest import ingest_batch
from  queue_service.worker import worker
import queue_service.jobs as queue_jobs
from  session_service.session_manager import sessions
from  processing.file_store import file_store, content_type_for
from  processing.fingerprint import jd_doc_id, scoped_id
from  rag.service import index_document_async, user_prefix
from  rag.chatbot import answer as chat_answer
from  llm_service.llm import chat_complete
from  grading import pipeline, institutes

from  routes.auth_routes import router as auth_router
from  database_service.authentication.auth_dependency import get_current_user, get_user_session
from  database_service.session_sync import (
    persist_session,
    reset_session_data,
)

from fastapi import BackgroundTasks

load_dotenv()

logging.basicConfig(level=logging.INFO)

# Max parallel LLM calls when re-scoring one criterion across all resumes
CRITERION_CONCURRENCY = 3


def compute_total(scores, weights=None):
    """Weighted average of per-criterion scores (equal weights by default)."""
    if not scores:
        return 0.0
    if weights is None or len(weights) != len(scores) or sum(weights) <= 0:
        return sum(scores) / len(scores)
    return sum(s * w for s, w in zip(scores, weights)) / sum(weights)


@asynccontextmanager
async def lifespan(app: FastAPI):

    await connect_database()

    queue_jobs.init_queue()          # durable job queue (MongoDB)
    await worker.start()             # grades queued resumes in the background
    # asyncio.create_task(asyncio.to_thread(institutes.warmup))   # load MiniLM without delaying startup

    yield

    await worker.stop()
    await close_database()


app = FastAPI(
    title="Resume Shortlisting API",
    version="2.0.0",
    lifespan=lifespan
)
app.include_router(auth_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/upload_jd")
async def upload_jd(
    user = Depends(get_current_user),
    file: UploadFile = File(... , description="The pdf format of Job Description"),
    session = Depends(get_user_session)
):

    if not (file.filename.lower().endswith(".pdf") or file.filename.lower().endswith(".docx")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF Job Descriptions are supported."
        )

    pdf_bytes = await file.read()

    jd_text = extract_text_from_document(file.filename , pdf_bytes)

    if not jd_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Unable to extract text from the uploaded JD."
        )

    # Same JD again (ignoring spacing/case) -> same criteria, straight from the cache
    uid = session.user_id

    skills = lookup_jd_skills(jd_text, uid)
    jd_from_cache = skills is not None

    if not jd_from_cache:
        skills = await extract_skills_from_jd(
            jd_text, uid
        )

    # A new JD starts a NEW BATCH: this user's queued jobs for the old JD are dropped
    session.batch_id = uuid.uuid4().hex
    await queue_jobs.job_queue.cancel_batch(uid)

    session.jd_name = file.filename
    session.jd_text = jd_text
    session.skills = skills
    session.results.clear()
    session.dirty_ids.clear()
    session.ingest_done = True
    session.status = ProcessingStatus()

    # original file for the "View JD" panel; this user's previous files are dropped
    file_store.clear(prefix=user_prefix(uid))
    file_store.put(scoped_id(uid, "jd"), file.filename, pdf_bytes)
    index_document_async(uid, jd_doc_id(jd_text), "jd", file.filename, jd_text)

    await reset_session_data(session)       # remove the old resumes from the database
    await persist_session(session)          # save the new JD + criteria

    return {
        "message": "JD uploaded successfully.",
        "jdName": file.filename,
        "skills": skills,
        "cached": jd_from_cache
    }


@app.post("/upload_cv")
async def upload_cv(
    background_tasks: BackgroundTasks,
    user=Depends(get_current_user),
    file: UploadFile = File(... , description="The CV upload that will be scanned shall either be a .zip containing multiple pdfs or a single .pdf file"),
    session = Depends(get_user_session)
):

    if len(session.skills) == 0:
        raise HTTPException(
            status_code=400,
            detail="Please upload a Job Description first."
        )

    filename = file.filename.lower()

    if not (
        filename.endswith(".pdf")
        or
        filename.endswith(".zip")
        or 
        filename.endswith(".docx")
    ):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and ZIP resumes are supported."
        )

    if session.status.processing:
        raise HTTPException(
            status_code=409,
            detail="Resumes are still being processed. Please wait for them to finish."
        )

    # Duplicates are detected by CONTENT while grading (same file name
    # does not mean same resume), so every uploaded file is queued.
    tmp_path = None

    if filename.endswith(".zip"):
        # Stream upload to disk so raw zip bytes never pile up in RAM
        fd, tmp_path = tempfile.mkstemp(suffix=".zip")
        try:
            with os.fdopen(fd, "wb") as tmp_file:
                shutil.copyfileobj(file.file, tmp_file)

            with zipfile.ZipFile(tmp_path) as zf:
                file_names = [
                    info.filename
                    for info in zf.infolist()
                    if not info.is_dir()
                    and info.filename.lower().endswith((".pdf", ".docx"))
                ]
        except zipfile.BadZipFile:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise HTTPException(status_code=400, detail="The ZIP file is not valid.")

        if not file_names:
            os.remove(tmp_path)
            return {
                "message": "No new resumes to process.",
                "total": 0
            }

        total_files = len(file_names)
        payload = tmp_path
    else:
        single_bytes = await file.read()
        total_files = 1
        payload = [(file.filename, single_bytes)]

    if not session.batch_id:
        session.batch_id = uuid.uuid4().hex

    status = session.status
    status.total = total_files
    status.processed = 0
    status.failed = 0
    status.skipped = 0
    status.error = ""
    status.user_paused = False
    status.processing = True
    session.ingest_done = False

    # Return at once. In the background the files are read and turned into
    # durable queue jobs; the worker grades them one by one and the leaderboard
    # fills in live (the frontend polls /status and /results).
    background_tasks.add_task(ingest_batch, session, payload, session.batch_id, worker)

    return {
        "message": "Processing started.",
        "total": total_files
    }



@app.get("/status")
def get_status(user = Depends(get_current_user),
    session = Depends(get_user_session)
):

    data = session.status.model_dump()

    if data["processing"] and worker.is_paused():
        data["paused"] = True
        data["error"] = worker.pause_reason     # e.g. Groq's daily limit; resumes by itself

    return data


@app.post("/scan/pause")
async def pause_scan(user = Depends(get_current_user),
    session = Depends(get_user_session)
):
    """Pause the running scan: no more resumes are sent to the LLM until it is resumed.
    The resume that is already being graded still finishes."""

    if not session.status.processing:
        raise HTTPException(status_code=409, detail="There is no scan in progress.")

    session.status.user_paused = True               # first, so nothing new is picked up
    held = await queue_jobs.job_queue.pause_user(session.user_id, session.batch_id)

    return {"paused": True, "held": held}


@app.post("/scan/resume")
async def resume_scan(user = Depends(get_current_user),
    session = Depends(get_user_session)
):
    """Continue a paused scan."""

    session.status.user_paused = False
    released = await queue_jobs.job_queue.resume_user(session.user_id, session.batch_id)
    worker.wake()

    return {"paused": False, "released": released}


@app.get("/queue")
async def queue_status(user = Depends(get_current_user),
    session = Depends(get_user_session)
):
    """Where this user's jobs stand in the queue (for diagnostics)."""

    counts = await queue_jobs.job_queue.summary(session.user_id, session.batch_id) if session.batch_id else {}

    return {
        "queued": counts.get("queued", 0),
        "running": counts.get("running", 0),
        "done": counts.get("done", 0),
        "failed": counts.get("dead", 0),
        "on_hold": counts.get("paused", 0),   # jobs held because the user paused the scan
        "grading": pipeline.snapshot(),      # how many resumes were graded locally / how many tokens were saved
        "paused": worker.is_paused(),
        "pause_reason": worker.pause_reason if worker.is_paused() else "",
    }



@app.get("/results")
def get_results(user = Depends(get_current_user),
    session = Depends(get_user_session)
):

    sorted_results = sorted(
        session.results,
        key=lambda x: x.total_score,
        reverse=True
    )

    return {

        "jdName": session.jd_name,

        "skills": session.skills,

        "rows": [
            row.model_dump(exclude={"cv_text"})
            for row in sorted_results
        ]
    }


@app.get("/download")
def download_results(
    weights: str | None = None,
    user=Depends(get_current_user),
    session = Depends(get_user_session)
):

    parsed_weights = None

    if weights:
        try:
            parsed_weights = [float(w) for w in weights.split(",")]
        except ValueError:
            parsed_weights = None

    if len(session.results) == 0:

        raise HTTPException(
            status_code=400,
            detail="No results available."
        )

    workbook = Workbook()

    worksheet = workbook.active

    worksheet.title = "Results"

    worksheet.append(

        ["CV Name"]

        +

        session.skills

        +

        ["Total Score"]

    )

    totals = {
        id(r): compute_total(r.scores, parsed_weights)
        for r in session.results
    }

    sorted_results = sorted(

        session.results,

        key=lambda x: totals[id(x)],

        reverse=True

    )

    for result in sorted_results:

        worksheet.append(

            [result.cv_name]

            +

            result.scores

            +

            [round(totals[id(result)], 2)]

        )

    stream = BytesIO()

    workbook.save(stream)

    stream.seek(0)

    return StreamingResponse(

        stream,

        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",

        headers={

            "Content-Disposition":

            "attachment; filename=resume_results.xlsx"

        }

    )



@app.post("/criteria")
async def add_or_change_criterion(
    request: CriterionRequest,
    background_tasks: BackgroundTasks,
    user = Depends(get_current_user),
    session = Depends(get_user_session)
):
    """
    Add a new criterion (index=None) or change an existing one (index=i).
    Only that one criterion is re-evaluated, for every resume currently
    on the leaderboard. All-or-nothing: if any resume fails to score,
    nothing is modified.
    """

    if session.status.processing:
        raise HTTPException(
            status_code=409,
            detail="Resumes are still being processed. Try again when they finish."
        )

    criterion = request.criterion.strip()

    if not criterion:
        raise HTTPException(status_code=400, detail="Criterion cannot be empty.")

    if len(session.skills) == 0 or len(session.results) == 0:
        raise HTTPException(
            status_code=400,
            detail="Nothing to re-evaluate. Upload a JD and resumes first."
        )

    n = len(session.skills)

    if request.index is None:
        index = n
    elif 0 <= request.index < n:
        index = request.index
    else:
        raise HTTPException(status_code=400, detail="Invalid criterion index.")

    for i, existing in enumerate(session.skills):
        if i != index and existing.strip().lower() == criterion.lower():
            raise HTTPException(
                status_code=409,
                detail="That criterion already exists."
            )

    missing_text = [
        r.cv_name for r in session.results if not r.cv_text.strip()
    ]

    if missing_text:
        raise HTTPException(
            status_code=409,
            detail=(
                "Some resumes were evaluated before re-scoring was supported "
                "and their text is not stored. Reset and re-upload the "
                f"resumes to use this feature: {', '.join(missing_text[:5])}"
            )
        )

    results_snapshot = list(session.results)

    # 1) reuse scores we already have for (this resume's CONTENT, this criterion)
    new_scores = [
        pipeline.lookup_criterion(r.cv_text, criterion, session.user_id) for r in results_snapshot
    ]

    to_score = [i for i, s in enumerate(new_scores) if s is None]
    reused = len(results_snapshot) - len(to_score)

    # 2) ask Groq only for the resumes that have no cached score
    semaphore = asyncio.Semaphore(CRITERION_CONCURRENCY)

    async def score_one(result):

        async with semaphore:

            for attempt in range(2):

                try:
                    return await asyncio.to_thread(
                        pipeline.score_criterion,
                        result.cv_text,
                        criterion,
                        session.user_id
                    )
                except DailyQuotaExceeded:
                    raise
                except Exception as exc:
                    logging.warning(
                        "Scoring %s failed (attempt %d): %s",
                        result.cv_name, attempt + 1, exc
                    )
                    await asyncio.sleep(3)

        return None

    try:
        fresh = await asyncio.gather(
            *[score_one(results_snapshot[i]) for i in to_score]
        )
    except DailyQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc))

    for i, value in zip(to_score, fresh):
        new_scores[i] = value

    failed = [
        r.cv_name for r, s in zip(results_snapshot, new_scores) if s is None
    ]

    if failed:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Could not evaluate {len(failed)} resume(s); nothing was "
                "changed. Please try again."
            )
        )

    if index == n:
        session.skills.append(criterion)
    else:
        session.skills[index] = criterion

    for result, score in zip(results_snapshot, new_scores):

        if index == n:
            result.scores.append(score)
        else:
            result.scores[index] = score

        result.total_score = compute_total(result.scores)

    for r in session.results:        # the education note follows the criteria (it is empty if that criterion is gone)
        r.edu_note = pipeline.education_note(r.cv_text, session.skills)

    session.dirty_ids.update(r.cv_id for r in session.results)
    background_tasks.add_task(persist_session, session)

    return {
        "message": "Criterion evaluated successfully.",
        "reused": reused,
        "evaluated": len(to_score),
        "skills": session.skills,
        "rows": [
            r.model_dump(exclude={"cv_text"})
            for r in session.results
        ]
    }


@app.delete("/criteria/{index}")
def remove_criterion(
    index: int,
    background_tasks: BackgroundTasks,
    user = Depends(get_current_user),
    session = Depends(get_user_session)
):
    """Remove a criterion. No LLM calls: scores are simply dropped."""

    if session.status.processing:
        raise HTTPException(
            status_code=409,
            detail="Resumes are still being processed. Try again when they finish."
        )

    if not (0 <= index < len(session.skills)):
        raise HTTPException(status_code=400, detail="Invalid criterion index.")

    if len(session.skills) <= 1:
        raise HTTPException(
            status_code=400,
            detail="At least one criterion must remain."
        )

    session.skills.pop(index)

    for result in session.results:

        if index < len(result.scores):
            result.scores.pop(index)

        result.total_score = compute_total(result.scores)

    for r in session.results:        # the education note follows the criteria (it is empty if that criterion is gone)
        r.edu_note = pipeline.education_note(r.cv_text, session.skills)

    session.dirty_ids.update(r.cv_id for r in session.results)
    background_tasks.add_task(persist_session, session)

    return {
        "message": "Criterion removed.",
        "skills": session.skills,
        "rows": [
            r.model_dump(exclude={"cv_text"})
            for r in session.results
        ]
    }


def _file_response(entry, disposition="inline"):
    name, data, content_type = entry
    return Response(
        content=data,
        media_type=content_type,
        headers={"Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(name)}"},
    )


@app.get("/resume/{cv_id}/file")
def resume_file(cv_id: str, user = Depends(get_current_user),
    session = Depends(get_user_session)
):
    """The original uploaded resume (for the preview panel and download)."""

    entry = file_store.get(scoped_id(session.user_id, cv_id))

    if entry is None:
        raise HTTPException(
            status_code=404,
            detail="The original file is no longer available (the server was restarted or the session was reset)."
        )

    return _file_response(entry)


@app.get("/resume/{cv_id}/text")
def resume_text(cv_id: str, user = Depends(get_current_user),
    session = Depends(get_user_session)
):
    """Extracted (anonymised) text of a resume on the leaderboard."""

    for r in session.results:
        if r.cv_id == cv_id:
            return {"name": r.cv_name, "text": r.cv_text}

    raise HTTPException(status_code=404, detail="Resume not found.")


@app.get("/jd/file")
def jd_file(user = Depends(get_current_user),
    session = Depends(get_user_session)
):

    entry = file_store.get(scoped_id(session.user_id, "jd"))

    if entry is None:
        raise HTTPException(status_code=404, detail="The original JD file is no longer available.")

    return _file_response(entry)


@app.get("/jd/text")
def jd_text(user = Depends(get_current_user),
    session = Depends(get_user_session)
):

    if not session.jd_text.strip():
        raise HTTPException(status_code=404, detail="No job description uploaded.")

    return {"name": session.jd_name, "text": session.jd_text}


@app.post("/chat")
async def chat(request: ChatRequest, user = Depends(get_current_user),
    session = Depends(get_user_session)
):
    """Ask questions about the JD and the resumes (answers are grounded in their content)."""

    message = request.message.strip()

    if not message:
        raise HTTPException(status_code=400, detail="Please type a question.")

    if session.status.processing:
        raise HTTPException(
            status_code=409,
            detail="The assistant is available once the evaluation has finished."
        )

    if not session.results:
        raise HTTPException(status_code=400, detail="Upload a JD and resumes first.")

    history = [m.model_dump() for m in request.history][-20:]

    try:
        return await asyncio.to_thread(
            chat_answer, message, history, request.weights, session, chat_complete
        )
    except DailyQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except Exception:
        logging.exception("Chat failed")
        raise HTTPException(status_code=502, detail="The assistant could not answer right now. Please try again.")


@app.post("/reset")
async def reset(user = Depends(get_current_user),
    session = Depends(get_user_session)
):

    uid = session.user_id

    session.batch_id = ""                       # stops this user's ingestion and discards queued jobs
    await queue_jobs.job_queue.cancel_batch(uid)

    session.jd_name = ""
    session.jd_text = ""
    session.skills = []
    session.results.clear()
    session.dirty_ids.clear()
    session.ingest_done = True
    session.status = ProcessingStatus()

    # original files hold contact details -> free now. Vectors are built from
    # the anonymised text and kept briefly so the same resumes can be reused.
    file_store.clear(prefix=user_prefix(uid))

    await reset_session_data(session)

    return {

        "message": "Session reset successfully."

    }
