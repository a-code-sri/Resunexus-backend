from typing import List, Set
from pydantic import BaseModel, Field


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
    # Raw resume text, kept server-side so a single criterion can be
    # re-scored later without re-uploading. Never sent to the frontend.
    cv_text: str = ""


class CriterionRequest(BaseModel):
    criterion: str
    # None -> add a new criterion; int -> change the criterion at that index
    index: int | None = None


class ProcessingStatus(BaseModel):
    processed: int = 0      # resumes graded so far (successfully)
    total: int = 0          # resumes in the current upload batch
    failed: int = 0         # resumes that could not be read / graded
    processing: bool = False
    error: str = ""         # batch-level problem (e.g. daily Groq limit)


class CurrentSession(BaseModel):
    user_id: str | None = None

    email: str = ""

    authenticated: bool = False


    jd_name: str = ""

    skills: List[str] = Field(default_factory=list)

    results: List[ResumeResult] = Field(default_factory=list)

    processed_files : Set[str] = Field(default_factory=set)

    # Bumped on reset / new JD so a still-running background batch can tell
    # that it is stale and must stop writing results.
    generation: int = 0
    status: ProcessingStatus = Field(
        default_factory=ProcessingStatus
    )