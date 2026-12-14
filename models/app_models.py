from typing import List, Set
import asyncio
from pydantic import BaseModel, Field, PrivateAttr, model_validator
from  processing.fingerprint import short_id


class JDExtractionOutput(BaseModel):
    skills: List[str] = Field(
        ...,
        min_length=10,
        max_length=10
    )


class SkillScore(BaseModel):
    name: str
    score: float


class CVScoreOutput(BaseModel):
    skills: List[SkillScore]
    total_score: float


class CriterionScoreOutput(BaseModel):
    score: float


class ResumeResult(BaseModel):
    cv_name: str
    scores: List[float]
    total_score: float
    # Anonymised resume text, kept server-side so a single criterion can be
    # re-scored later without re-uploading. Never sent to the frontend.
    cv_text: str = ""
    # How the education criterion was scored when it was done locally (empty when the LLM judged it)
    edu_note: str = ""
    # Identity of the resume = fingerprint of its content (NOT its file name,
    # which may be shared by different resumes). Filled in automatically.
    cv_id: str = ""

    @model_validator(mode="after")
    def _fill_cv_id(self):
        if not self.cv_id:
            self.cv_id = short_id(self.cv_text, fallback=self.cv_name)
        return self


class ChatMessage(BaseModel):
    role: str          # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = Field(default_factory=list)   # last exchanges, oldest first
    weights: List[float] | None = None                         # the weights currently set in the UI


class CriterionRequest(BaseModel):
    criterion: str
    # None -> add a new criterion; int -> change the criterion at that index
    index: int | None = None


class ProcessingStatus(BaseModel):
    processed: int = 0      # resumes graded so far (successfully)
    total: int = 0          # resumes in the current upload batch
    failed: int = 0         # resumes that could not be read / graded (or gave up after retries)
    skipped: int = 0        # duplicates (same content already on the leaderboard)
    processing: bool = False
    error: str = ""         # batch-level problem (e.g. daily Groq limit)
    paused: bool = False    # the queue is waiting (e.g. Groq daily limit); resumes automatically
    user_paused: bool = False   # the user pressed "Pause scan": nothing is sent to the LLM until they resume


class CurrentSession(BaseModel):
    user_id: str | None = None

    email: str = ""

    authenticated: bool = False


    jd_name: str = ""

    # extracted JD text: used for the JD viewer and the chatbot
    jd_text: str = ""

    skills: List[str] = Field(default_factory=list)

    results: List[ResumeResult] = Field(default_factory=list)

    processed_files : Set[str] = Field(default_factory=set)

    # Identifies the current batch of grading jobs. A new JD / reset starts a
    # new batch; queued jobs of an older batch are discarded.
    batch_id: str = ""

    # False while uploaded files are still being read and turned into jobs
    ingest_done: bool = True

    # resumes whose data changed and still has to be saved to the database
    dirty_ids: Set[str] = Field(default_factory=set)

    last_active: float = 0.0

    _persist_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    status: ProcessingStatus = Field(
        default_factory=ProcessingStatus
    )
