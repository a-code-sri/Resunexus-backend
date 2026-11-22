import asyncio
import json
import os
import re
import time
from typing import List, Tuple

from  models.app_models import (
    JDExtractionOutput,
    CVScoreOutput,
)
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)
from langchain_groq import ChatGroq
from  llm_service.rate_limiter import (
    DailyQuotaExceeded,
    classify_error,
    get_limiter,
    retry_after_seconds,
)
llm = ChatGroq(
    model=os.getenv(
        "GROQ_MODEL",
        "llama-3.3-70b-versatile"
    ),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
    max_retries=0  # retries are handled by _call_groq + the rate limiter
)
MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

MAX_ATTEMPTS = 5


def _estimate_tokens(*texts: str, output_tokens: int = 600) -> int:
    """Rough token cost of a call: ~3.5 chars/token for input + expected reply."""
    return int(sum(len(t) for t in texts) / 3.5) + output_tokens


def _call_groq(invoke, estimated_tokens: int, model: str = None):
    """
    Run one Groq call through the token-bucket rate limiter.

    1. wait until the bucket has room for this call (acquire)
    2. call Groq
    3. success  -> reconcile the estimate with the real token usage
       429      -> make everyone wait for the time Groq asked, then retry
       daily cap -> stop with a clear error (waiting is pointless)
    """

    limiter = get_limiter(model or MODEL_NAME)

    last_error = None

    for attempt in range(MAX_ATTEMPTS):

        limiter.acquire(estimated_tokens)

        try:
            result = invoke()

        except Exception as exc:

            last_error = exc
            kind = classify_error(exc)

            if kind == "daily":
                raise DailyQuotaExceeded(
                    "Groq's daily free-tier limit has been reached. "
                    "Try again later, or upgrade the Groq plan."
                ) from exc

            delay = retry_after_seconds(exc, default=min(2 ** attempt, 20)) + 0.5

            if kind == "rate_tokens":
                limiter.penalize(delay, "tokens")
            elif kind == "rate_requests":
                limiter.penalize(delay, "requests")
            else:
                time.sleep(min(2 ** attempt, 10))   # e.g. a one-off 400/5xx
            continue

        usage = getattr(result, "usage_metadata", None)

        if isinstance(usage, dict) and usage.get("total_tokens"):
            limiter.reconcile(estimated_tokens, usage["total_tokens"])

        return result

    raise last_error


async def extract_skills_from_jd(
    jd_text: str,
) -> List[str]:

    system_prompt = (
        "You analyze job descriptions and extract the 8 most important required skills.\n"
        "Skills should be short capability phrases, e.g., 'Python programming', "
        "'Project management', 'Stakeholder communication'.\n"
        "Apart from these 8 skills there will be two additional skills.\n"
        "One of them is exactly : 'Bachelors/Masters degree from premier institute'.\n"
        "The other one is exactly: 'Work experience in premier company in decent job role'.\n"
        "Finally, return exactly 10 unique skills in JSON format ONLY, with no extra text."
    )

    user_prompt = (
        "Here is the full text of a job description:\n"
        "```text\n"
        f"{jd_text}\n"
        "```\n"
        "Extract the 10 most important required skills.\n"
        "Return JSON only."
    )
    structured_llm = llm.with_structured_output(
        JDExtractionOutput
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    # run in a worker thread so waiting for the rate limiter never
    # blocks the server's event loop
    result = await asyncio.to_thread(
        _call_groq,
        lambda: structured_llm.invoke(messages),
        _estimate_tokens(system_prompt, user_prompt, output_tokens=500),
    )

    return result.skills

def score_cv_against_skills(
    cv_text: str,
    skills: List[str]
) -> Tuple[List[float], float]:

    skills_text = "\n".join(

        f"{i+1}. {s}"

        for i, s in enumerate(skills)
    )

    system_prompt = (
        "You are evaluating a candidate CV against a list of 10 required job skills.\n"
        "For each skill, assign a score from 0 to 10 based on semantic relevance.\n"
        "Consider synonyms, related tools and responsibilities.\n"
        "For education-related skills, evaluate the degree and institution.\n"
        "For company and work-experience skills, evaluate the employer, "
        "job role, experience and responsibilities stated in the CV.\n"
        "Return JSON only."
    )

    user_prompt = (
        "Required skills:\n"
        f"{skills_text}\n\n"
        "CV full text:\n"
        "```text\n"
        f"{cv_text}\n"
        "```\n"
        "Return JSON only."
    )

    structured_llm = llm.with_structured_output(
        CVScoreOutput
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result = _call_groq(
        lambda: structured_llm.invoke(messages),
        _estimate_tokens(system_prompt, user_prompt, output_tokens=900),
    )

    scores = []

    lookup = {

        s.name: s.score

        for s in result.skills
    }

    for skill in skills:

        scores.append(

            lookup.get(skill, 0.0)
        )

    return scores, result.total_score



# ---------------------------------------------------------------------------
# Single-criterion scoring (used when adding / changing a criterion)
# ---------------------------------------------------------------------------

# Optional: use a different model just for criterion re-scoring
# (it then gets its own rate-limit bucket, since Groq limits are per model).
CRITERION_MODEL = os.getenv("GROQ_CRITERION_MODEL")

# Very long CVs are truncated to keep token use predictable.
MAX_CV_CHARS = int(os.getenv("GROQ_MAX_CV_CHARS", "12000"))

_criterion_llm = (
    ChatGroq(
        model=CRITERION_MODEL,
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,
        max_retries=0,
    )
    if CRITERION_MODEL
    else llm
).bind(response_format={"type": "json_object"})


def _parse_score(text: str) -> float:

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return float(data["score"])
        return float(data)
    except Exception:
        pass

    match = re.search(r"-?\d+(?:\.\d+)?", text or "")

    if not match:
        raise ValueError(f"No score found in model reply: {text!r}")

    return float(match.group(0))


def score_cv_for_criterion(
    cv_text: str,
    criterion: str
) -> float:
    """Score one CV against ONE criterion (0-10)."""

    system_prompt = (
        "You are evaluating a candidate CV against ONE required job criterion.\n"
        "Assign a score from 0 to 10 based on semantic relevance.\n"
        "Consider synonyms, related tools and responsibilities.\n"
        "For education-related criteria, evaluate the degree and institution.\n"
        "For company and work-experience criteria, evaluate the employer, "
        "job role, experience and responsibilities stated in the CV.\n"
        'Reply with JSON only, in exactly this form: {"score": <number from 0 to 10>}'
    )

    user_prompt = (
        "Required criterion:\n"
        f"{criterion}\n\n"
        "CV full text:\n"
        "```text\n"
        f"{cv_text[:MAX_CV_CHARS]}\n"
        "```\n"
        'Reply with JSON only: {"score": <number from 0 to 10>}'
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    reply = _call_groq(
        lambda: _criterion_llm.invoke(messages),
        _estimate_tokens(system_prompt, user_prompt),
        model=CRITERION_MODEL or MODEL_NAME,
    )

    return max(0.0, min(10.0, _parse_score(reply.content)))