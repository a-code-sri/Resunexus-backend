import io
import os
import asyncio
import zipfile
import logging
from io import BytesIO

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

from  session_service.current_session import current_session
from  processing.pdf_utils import extract_text_from_document
from  llm_service.llm import (
    extract_skills_from_jd,
    lookup_jd_skills,
    lookup_cached_score,
    score_cv_for_criterion,
)
from  llm_service.rate_limiter import DailyQuotaExceeded
from  models.app_models import CriterionRequest, ProcessingStatus, ChatRequest
from  processing.file_processing import process_batch
from  processing.file_store import file_store, content_type_for
from  processing.fingerprint import jd_doc_id
from  rag.service import index_document_async, sweep_async
from  rag.chatbot import answer as chat_answer
from  llm_service.llm import chat_complete

from  routes.auth_routes import router as auth_router
from  database_service.authentication.auth_dependency import get_current_user
from  database_service.session_sync import (
    sync_session_to_database,
    reset_database_session,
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

    yield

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
    file: UploadFile = File(... , description="The pdf format of Job Description")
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
    skills = lookup_jd_skills(jd_text)
    jd_from_cache = skills is not None

    if not jd_from_cache:
        skills = await extract_skills_from_jd(
            jd_text
        )

    current_session.jd_name = file.filename
    current_session.jd_text = jd_text
    current_session.skills = skills

    # original file for the "View JD" panel; the previous batch's files are dropped
    file_store.clear()
    file_store.put("jd", file.filename, pdf_bytes)
    index_document_async(jd_doc_id(jd_text), "jd", file.filename, jd_text)

    current_session.results.clear()

    current_session.processed_files.clear()

    current_session.generation += 1          # stops any running batch

    current_session.status = ProcessingStatus()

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
    file: UploadFile = File(... , description="The CV upload that will be scanned shall either be a .zip containing multiple pdfs or a single .pdf file")
):

    if len(current_session.skills) == 0:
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

    if current_session.status.processing:
        raise HTTPException(
            status_code=409,
            detail="Resumes are still being processed. Please wait for them to finish."
        )

    # Duplicates are detected by CONTENT while grading (same file name
    # does not mean same resume), so every uploaded file is queued.
    files = []      # (filename, bytes)

    if filename.endswith(".zip"):

        zip_bytes = await file.read()

        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="The ZIP file is not valid.")

        with zf:

            for info in zf.infolist():

                name = info.filename.lower()

                if info.is_dir() or not (name.endswith(".pdf") or name.endswith(".docx")):
                    continue

                files.append((info.filename, zf.read(info)))

    else:

        files.append((file.filename, await file.read()))

    if not files:
        return {
            "message": "No new resumes to process.",
            "total": 0
        }

    status = current_session.status
    status.total = len(files)
    status.processed = 0
    status.failed = 0
    status.skipped = 0
    status.error = ""
    status.processing = True

    generation = current_session.generation

    async def run_batch():
        await process_batch(files, generation)

        if current_session.generation == generation:
            # mark & sweep: keep only what is on the leaderboard (+ the JD);
            # vectors of resumes from an earlier batch that did not come back are freed
            keep = {r.cv_id for r in current_session.results}
            keep.add(jd_doc_id(current_session.jd_text))
            sweep_async(keep)
            file_store.keep_only(keep | {"jd"})

        await sync_session_to_database(current_session.email)

    # Return immediately; the leaderboard fills in live as each resume is
    # graded (the frontend polls /status and /results).
    background_tasks.add_task(run_batch)

    return {
        "message": "Processing started.",
        "total": len(files)
    }



@app.get("/status")
def get_status(user = Depends(get_current_user)):

    return current_session.status.model_dump()



@app.get("/results")
def get_results(user = Depends(get_current_user)):

    sorted_results = sorted(
        current_session.results,
        key=lambda x: x.total_score,
        reverse=True
    )

    return {

        "jdName": current_session.jd_name,

        "skills": current_session.skills,

        "rows": [
            row.model_dump(exclude={"cv_text"})
            for row in sorted_results
        ]
    }


@app.get("/download")
def download_results(
    weights: str | None = None,
    user=Depends(get_current_user)
):

    parsed_weights = None

    if weights:
        try:
            parsed_weights = [float(w) for w in weights.split(",")]
        except ValueError:
            parsed_weights = None

    if len(current_session.results) == 0:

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

        current_session.skills

        +

        ["Total Score"]

    )

    totals = {
        id(r): compute_total(r.scores, parsed_weights)
        for r in current_session.results
    }

    sorted_results = sorted(

        current_session.results,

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
    user = Depends(get_current_user)
):
    """
    Add a new criterion (index=None) or change an existing one (index=i).
    Only that one criterion is re-evaluated, for every resume currently
    on the leaderboard. All-or-nothing: if any resume fails to score,
    nothing is modified.
    """

    if current_session.status.processing:
        raise HTTPException(
            status_code=409,
            detail="Resumes are still being processed. Try again when they finish."
        )

    criterion = request.criterion.strip()

    if not criterion:
        raise HTTPException(status_code=400, detail="Criterion cannot be empty.")

    if len(current_session.skills) == 0 or len(current_session.results) == 0:
        raise HTTPException(
            status_code=400,
            detail="Nothing to re-evaluate. Upload a JD and resumes first."
        )

    n = len(current_session.skills)

    if request.index is None:
        index = n
    elif 0 <= request.index < n:
        index = request.index
    else:
        raise HTTPException(status_code=400, detail="Invalid criterion index.")

    for i, existing in enumerate(current_session.skills):
        if i != index and existing.strip().lower() == criterion.lower():
            raise HTTPException(
                status_code=409,
                detail="That criterion already exists."
            )

    missing_text = [
        r.cv_name for r in current_session.results if not r.cv_text.strip()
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

    results_snapshot = list(current_session.results)

    # 1) reuse scores we already have for (this resume's CONTENT, this criterion)
    new_scores = [
        lookup_cached_score(r.cv_text, criterion) for r in results_snapshot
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
                        score_cv_for_criterion,
                        result.cv_text,
                        criterion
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
        current_session.skills.append(criterion)
    else:
        current_session.skills[index] = criterion

    for result, score in zip(results_snapshot, new_scores):

        if index == n:
            result.scores.append(score)
        else:
            result.scores[index] = score

        result.total_score = compute_total(result.scores)

    background_tasks.add_task(sync_session_to_database, current_session.email)

    return {
        "message": "Criterion evaluated successfully.",
        "reused": reused,
        "evaluated": len(to_score),
        "skills": current_session.skills,
        "rows": [
            r.model_dump(exclude={"cv_text"})
            for r in current_session.results
        ]
    }


@app.delete("/criteria/{index}")
def remove_criterion(
    index: int,
    background_tasks: BackgroundTasks,
    user = Depends(get_current_user)
):
    """Remove a criterion. No LLM calls: scores are simply dropped."""

    if current_session.status.processing:
        raise HTTPException(
            status_code=409,
            detail="Resumes are still being processed. Try again when they finish."
        )

    if not (0 <= index < len(current_session.skills)):
        raise HTTPException(status_code=400, detail="Invalid criterion index.")

    if len(current_session.skills) <= 1:
        raise HTTPException(
            status_code=400,
            detail="At least one criterion must remain."
        )

    current_session.skills.pop(index)

    for result in current_session.results:

        if index < len(result.scores):
            result.scores.pop(index)

        result.total_score = compute_total(result.scores)

    background_tasks.add_task(sync_session_to_database, current_session.email)

    return {
        "message": "Criterion removed.",
        "skills": current_session.skills,
        "rows": [
            r.model_dump(exclude={"cv_text"})
            for r in current_session.results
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
def resume_file(cv_id: str, user = Depends(get_current_user)):
    """The original uploaded resume (for the preview panel and download)."""

    entry = file_store.get(cv_id)

    if entry is None:
        raise HTTPException(
            status_code=404,
            detail="The original file is no longer available (the server was restarted or the session was reset)."
        )

    return _file_response(entry)


@app.get("/resume/{cv_id}/text")
def resume_text(cv_id: str, user = Depends(get_current_user)):
    """Extracted (anonymised) text of a resume on the leaderboard."""

    for r in current_session.results:
        if r.cv_id == cv_id:
            return {"name": r.cv_name, "text": r.cv_text}

    raise HTTPException(status_code=404, detail="Resume not found.")


@app.get("/jd/file")
def jd_file(user = Depends(get_current_user)):

    entry = file_store.get("jd")

    if entry is None:
        raise HTTPException(status_code=404, detail="The original JD file is no longer available.")

    return _file_response(entry)


@app.get("/jd/text")
def jd_text(user = Depends(get_current_user)):

    if not current_session.jd_text.strip():
        raise HTTPException(status_code=404, detail="No job description uploaded.")

    return {"name": current_session.jd_name, "text": current_session.jd_text}


@app.post("/chat")
async def chat(request: ChatRequest, user = Depends(get_current_user)):
    """Ask questions about the JD and the resumes (answers are grounded in their content)."""

    message = request.message.strip()

    if not message:
        raise HTTPException(status_code=400, detail="Please type a question.")

    if current_session.status.processing:
        raise HTTPException(
            status_code=409,
            detail="The assistant is available once the evaluation has finished."
        )

    if not current_session.results:
        raise HTTPException(status_code=400, detail="Upload a JD and resumes first.")

    history = [m.model_dump() for m in request.history][-20:]

    try:
        return await asyncio.to_thread(
            chat_answer, message, history, request.weights, current_session, chat_complete
        )
    except DailyQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except Exception:
        logging.exception("Chat failed")
        raise HTTPException(status_code=502, detail="The assistant could not answer right now. Please try again.")


@app.post("/reset")
def reset(background_tasks : BackgroundTasks , user = Depends(get_current_user)):

    current_session.jd_name = ""

    current_session.jd_text = ""

    current_session.skills.clear()

    current_session.results.clear()

    current_session.processed_files.clear()

    current_session.generation += 1          # stops any running batch

    current_session.status = ProcessingStatus()

    # original files hold contact details -> free now. Vectors are built from
    # the anonymised text and kept briefly so the same resumes can be reused.
    file_store.clear()

    background_tasks.add_task(reset_database_session,current_session.email)

    return {

        "message": "Session reset successfully."

    }