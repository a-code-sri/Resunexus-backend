import asyncio
import itertools
import json
from grading.education import ensure_education_criterion
import os
import re
import time
from typing import List, Tuple

import logging
import threading

from processing.fingerprint import fingerprint
from llm_service.cache import (
    jd_cache,
    jd_key,
    score_cache,
    score_key,
)
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)
from langchain_groq import ChatGroq
from llm_service.rate_limiter import (
    DailyQuotaExceeded,
    classify_error,
    get_limiter,
    retry_after_seconds,
)

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)
SECONDARY_MODEL_NAME = os.getenv(
    "GROQ_SECONDARY_MODEL",
    "openai/gpt-oss-20b"
)
SCORING_MODELS = [m for m in dict.fromkeys([MODEL_NAME, SECONDARY_MODEL_NAME]) if m]

llm = ChatGroq(
    model=MODEL_NAME,
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
    max_retries=0  # retries are handled by _call_groq + the rate limiter
)

# Bump a version whenever the matching prompt/rubric changes: cached results
# made with the old prompt then simply stop matching.
JD_PROMPT_VERSION = "jd-v3"
SCORE_PROMPT_VERSION = "score-v2"

MAX_ATTEMPTS = 5


def _estimate_tokens(*texts: str, output_tokens: int = 600) -> int:
    """Rough token cost of a call: ~3.5 chars/token for input + expected reply."""
    return int(sum(len(t) for t in texts) / 3.5) + output_tokens


def _cached_tokens(reply) -> int:
    """Prompt tokens Groq served from its prompt cache for this reply (0 if unknown)."""

    try:
        usage = getattr(reply, "usage_metadata", None) or {}
        n = (usage.get("input_token_details") or {}).get("cache_read")

        if not n:
            meta = getattr(reply, "response_metadata", None) or {}
            details = (meta.get("token_usage") or {}).get("prompt_tokens_details") or {}
            n = details.get("cached_tokens")

        return int(n or 0)

    except Exception:
        return 0


def _call_groq(invoke, estimated_tokens: int, model: str = None, validate=None):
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

            if validate is not None:
                validate(result)   # e.g. unparsable reply -> retry like any other failure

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

        # Groq does not count cached prompt tokens towards the rate limit,
        # so give those back to the bucket.
        cached = _cached_tokens(result)

        if cached:
            limiter.refund(cached)
            logging.info("Groq prompt cache hit: %d prompt tokens reused", cached)

        return result

    raise last_error


def _parse_skills(text: str) -> List[str]:
    """The criteria list from the model's JSON reply: trimmed, unique, at most 10."""

    try:
        data = json.loads(text)
    except Exception:
        raise ValueError(f"Reply was not valid JSON: {str(text)[:120]!r}")

    items = data.get("skills") if isinstance(data, dict) else data

    if not isinstance(items, list):
        raise ValueError("No 'skills' list in the reply")

    skills, seen = [], set()

    for item in items:
        name = str(item.get("skill", item.get("name", "")) if isinstance(item, dict) else item).strip()
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            skills.append(name)

    if len(skills) < 5:
        raise ValueError(f"Too few criteria returned ({len(skills)})")

    return skills[:10]


def lookup_jd_skills(jd_text: str, scope: str = ""):
    """Criteria previously extracted from this exact JD (whitespace/case-insensitive), or None."""

    hit = jd_cache.get(jd_key(scope, JD_PROMPT_VERSION, MODEL_NAME, jd_text))

    return list(hit) if hit is not None else None


async def extract_skills_from_jd(
    jd_text: str,
    scope: str = "",
) -> List[str]:

    cached = lookup_jd_skills(jd_text, scope)

    if cached is not None:
        return cached

    system_prompt = (
        "You analyze job descriptions and extract the 8 most important required skills.\n"
        "Skills should be short capability phrases, e.g., 'Python programming', "
        "'Project management', 'Stakeholder communication'.\n"
        "Apart from these 8 skills there will be two additional skills.\n"
        "One of them is exactly : 'Bachelors/Masters degree from premier institute'.\n"
        "The other one is exactly: 'Work experience in premier company in decent job role'.\n"
        "Finally, return exactly 10 unique skills as JSON only, in exactly this form: "
        '{"skills": ["skill 1", "skill 2", ..., "skill 10"]}. '
        "Do not call any tools and add no extra text."
    )

    user_prompt = (
        "Here is the full text of a job description:\n"
        "```text\n"
        f"{jd_text}\n"
        "```\n"
        "Extract the 10 most important required skills.\n"
        "Return JSON only."
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    # JSON mode (no tool calling): avoids Groq's "tool call validation failed" errors
    client = _scoring_llm(MODEL_NAME)

    # run in a worker thread so waiting for the rate limiter never
    # blocks the server's event loop
    reply = await asyncio.to_thread(
        _call_groq,
        lambda: client.invoke(messages),
        _estimate_tokens(system_prompt, user_prompt, output_tokens=500),
        MODEL_NAME,
        lambda r: _parse_skills(r.content),     # unusable output -> retried
    )

    # the education criterion is scored by code, so its wording must be exactly the canonical one
    skills = ensure_education_criterion(_parse_skills(reply.content))

    jd_cache.set(jd_key(scope, JD_PROMPT_VERSION, MODEL_NAME, jd_text), tuple(skills))

    return skills


# ---------------------------------------------------------------------------
# CV scoring: one prompt layout, one cache, shared by both entry points
# ---------------------------------------------------------------------------

CRITERION_MODEL = os.getenv("GROQ_CRITERION_MODEL")

# Very long CVs are truncated to keep token use predictable.
MAX_CV_CHARS = int(os.getenv("GROQ_MAX_CV_CHARS", "12000"))

# Groq keeps a cached prompt prefix for about 2 hours without use. We only
# *predict* cache hits for 100 minutes to stay safely inside that.
PREFIX_CACHE_MINUTES = 100

SCORING_SYSTEM_PROMPT = (
    "You are an expert recruiter. You are given a candidate CV followed by a "
    "numbered list of job criteria.\n"
    "For each criterion, assign a score from 0 to 10 based on the semantic "
    "relevance of the CV to it.\n"
    "Consider synonyms, related tools and responsibilities.\n"
    "For education-related criteria, evaluate the degree and institution.\n"
    "For company and work-experience criteria, evaluate the employer, job "
    "role, experience and responsibilities stated in the CV.\n"
    "Contact details in the CV were replaced by XXX; ignore them.\n"
    "Reply with JSON only."
)

_clients = {}
_clients_lock = threading.Lock()
_rr_counter = itertools.count()
_rr_lock = threading.Lock()


def _pick_scoring_model(cv_hash: str) -> str:
    """Prefer a model that already cached this CV prefix; otherwise round-robin across SCORING_MODELS."""
    for m in SCORING_MODELS:
        if _recently_sent(m, cv_hash):
            return m
    with _rr_lock:
        idx = next(_rr_counter) % len(SCORING_MODELS)
    return SCORING_MODELS[idx]


def _scoring_llm(model: str):
    """JSON-mode client for `model` (no tools, so every call shares one prompt prefix)."""

    with _clients_lock:

        if model not in _clients:

            base = llm if model == MODEL_NAME else ChatGroq(
                model=model,
                api_key=os.getenv("GROQ_API_KEY"),
                temperature=0,
                max_retries=0,
            )

            _clients[model] = base.bind(response_format={"type": "json_object"})

        return _clients[model]


def _cv_block(cv_text: str) -> str:
    return f"CV full text:\n```text\n{cv_text[:MAX_CV_CHARS]}\n```\n\n"


def _task_text(criteria: List[str]) -> str:

    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(criteria))

    return (
        "Score the CV above on each of these criteria:\n"
        f"{numbered}\n\n"
        'Reply with JSON only, in exactly this form: {"scores": [<number 0-10 '
        f"for criterion 1>, <number for criterion 2>, ...]}} with exactly "
        f"{len(criteria)} number(s), in the same order."
    )


def _parse_scores(text: str, n: int) -> List[float]:

    data = None

    try:
        data = json.loads(text)
    except Exception:
        pass

    values = None

    if isinstance(data, dict):
        values = data.get("scores")
    elif isinstance(data, list):
        values = data

    if isinstance(values, list):
        values = [v.get("score") if isinstance(v, dict) else v for v in values]
    else:
        values = re.findall(r"-?\d+(?:\.\d+)?", text or "")

    if len(values) != n:
        raise ValueError(f"Expected {n} scores, got {len(values)}: {text!r}")

    return [max(0.0, min(10.0, float(v))) for v in values]


# fingerprint -> when we last sent this CV to a model (to predict Groq cache hits)
_prefix_seen = {}
_prefix_lock = threading.Lock()


def _recently_sent(model: str, cv_hash: str) -> bool:

    with _prefix_lock:
        sent_at = _prefix_seen.get((model, cv_hash))

    return sent_at is not None and time.time() - sent_at < PREFIX_CACHE_MINUTES * 60


def _mark_sent(model: str, cv_hash: str) -> None:

    with _prefix_lock:

        if len(_prefix_seen) > 5000:
            cutoff = time.time() - PREFIX_CACHE_MINUTES * 60
            for k in [k for k, t in _prefix_seen.items() if t < cutoff]:
                del _prefix_seen[k]

        _prefix_seen[(model, cv_hash)] = time.time()


def _score_with_groq(cv_text: str, cv_hash: str, criteria: List[str], model: str) -> List[float]:
    """Ask Groq to score `criteria` (these are the ones NOT found in the cache)."""

    cv_block = _cv_block(cv_text)
    task = _task_text(criteria)
    n = len(criteria)
    out_tokens = 500 + 25 * n

    messages = [
        SystemMessage(content=SCORING_SYSTEM_PROMPT),
        HumanMessage(content=cv_block + task),
    ]

    client = _scoring_llm(model)

    # If this CV was sent to this model recently, Groq most likely has its
    # prefix cached, so only the task part will be charged to the rate limit.
    if _recently_sent(model, cv_hash):
        estimate = _estimate_tokens(task, output_tokens=out_tokens)
    else:
        estimate = _estimate_tokens(
            SCORING_SYSTEM_PROMPT, cv_block, task, output_tokens=out_tokens
        )

    reply = _call_groq(
        lambda: client.invoke(messages),
        estimate,
        model=model,
        validate=lambda r: _parse_scores(r.content, n),
    )

    _mark_sent(model, cv_hash)

    return _parse_scores(reply.content, n)


def lookup_cached_score(cv_text: str, criterion: str, model: str = None, scope: str = ""):
    """Cached score for (this CV content, this criterion), or None."""

    cv_hash = fingerprint(cv_text)
    models_to_check = [model] if model else (
        [CRITERION_MODEL] if CRITERION_MODEL else SCORING_MODELS
    )

    for m in models_to_check:
        hit = score_cache.get(
            score_key(scope, SCORE_PROMPT_VERSION, m, cv_hash, criterion)
        )
        if hit is not None:
            return hit

    return None


def score_cv_against_skills(
    cv_text: str,
    skills: List[str],
    scope: str = "",
) -> Tuple[List[float], float]:
    """
    Score a CV on all `skills`. Scores already in the cache (same CV content,
    same criterion) are reused; only the missing ones are sent to Groq across
    SCORING_MODELS in parallel.
    """

    cv_hash = fingerprint(cv_text)
    scores = [None] * len(skills)

    for i, skill in enumerate(skills):
        for m in SCORING_MODELS:
            hit = score_cache.get(
                score_key(scope, SCORE_PROMPT_VERSION, m, cv_hash, skill)
            )
            if hit is not None:
                scores[i] = hit
                break

    missing = [i for i, sc in enumerate(scores) if sc is None]

    if missing:
        chosen_model = _pick_scoring_model(cv_hash)

        fresh = _score_with_groq(
            cv_text, cv_hash, [skills[i] for i in missing], chosen_model
        )

        for i, value in zip(missing, fresh):
            scores[i] = value
            score_cache.set(
                score_key(scope, SCORE_PROMPT_VERSION, chosen_model, cv_hash, skills[i]),
                value,
            )

    else:
        logging.info("All %d criteria served from the score cache", len(skills))

    total = sum(scores) / len(scores) if scores else 0.0

    return scores, total


def score_cv_for_criterion(
    cv_text: str,
    criterion: str,
    scope: str = "",
) -> float:
    """Score one CV against ONE criterion (0-10), using the cache when possible."""

    cached = lookup_cached_score(cv_text, criterion, scope=scope)

    if cached is not None:
        return cached

    cv_hash = fingerprint(cv_text)
    model = CRITERION_MODEL or _pick_scoring_model(cv_hash)

    value = _score_with_groq(cv_text, cv_hash, [criterion], model)[0]

    score_cache.set(
        score_key(scope, SCORE_PROMPT_VERSION, model, cv_hash, criterion), value
    )

    return value


# ---------------------------------------------------------------------------
# Chatbot completion (plain text answer, same rate limiter as grading)
# ---------------------------------------------------------------------------

CHAT_MAX_TOKENS = int(os.getenv("CHAT_MAX_TOKENS", "900"))


def chat_complete(system_prompt: str, user_prompt: str) -> str:

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    client = llm.bind(max_tokens=CHAT_MAX_TOKENS)

    reply = _call_groq(
        lambda: client.invoke(messages),
        _estimate_tokens(system_prompt, user_prompt, output_tokens=CHAT_MAX_TOKENS // 2),
        validate=lambda r: (_ for _ in ()).throw(ValueError("empty reply"))
        if not str(r.content).strip() else None,
    )

    return str(reply.content).strip()