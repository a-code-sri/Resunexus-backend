import json
import os
import time
from typing import List, Tuple

from  models.app_models import (
    JDExtractionOutput,
    CVScoreOutput,
    CriterionScoreOutput,
)
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)
from langchain_groq import ChatGroq
llm = ChatGroq(
    model=os.getenv(
        "GROQ_MODEL",
        "llama-3.3-70b-versatile"
    ),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)
MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)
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
        "Finally, return exactly 10 unique skills in JSON-like format without performing any tool calling, with no extra text.\n"
        "Do make use of any tool calling for any of the tasks mentioned above."
    )

    user_prompt = (
        "Here is the full text of a job description:\n"
        "```text\n"
        f"{jd_text}\n"
        "```\n"
        "Extract the 10 most important required skills.\n"
        "Return JSON only."
    )
    structured_llm =structured_llm = llm.with_structured_output(
            JDExtractionOutput  
    )
    result = structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

    time.sleep(2)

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

    result = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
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
        "Return JSON only."
    )

    user_prompt = (
        "Required criterion:\n"
        f"{criterion}\n\n"
        "CV full text:\n"
        "```text\n"
        f"{cv_text}\n"
        "```\n"
        "Return JSON only."
    )

    structured_llm = llm.with_structured_output(
        CriterionScoreOutput
    )

    result = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
    )

    return max(0.0, min(10.0, float(result.score)))