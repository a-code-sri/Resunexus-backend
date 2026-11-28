"""
Background indexing for the chatbot. Nothing here ever blocks grading or the
leaderboard: work is queued to ONE worker thread (so tasks run in order and
the sweep always runs after the indexing tasks queued before it).
"""

import logging
from concurrent.futures import ThreadPoolExecutor

from  rag.store import VectorStore

store = VectorStore()

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-index")


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        logging.exception("Background RAG task failed")


def index_document_async(doc_id, kind, name, text):
    """Queue embedding of a resume/JD. Already-indexed content is skipped by the store."""
    return _executor.submit(_safe, store.add_document, doc_id, kind, name, text)


def sweep_async(keep_ids):
    """Queue removal of every vector that is not in `keep_ids` (frees memory)."""
    return _executor.submit(_safe, store.retain, set(keep_ids))


def ensure_indexed(session, jd_id):
    """Safety net used by the chatbot: index anything still missing (e.g. after a restart)."""

    for r in session.results:
        if r.cv_text.strip():
            store.add_document(r.cv_id, "cv", r.cv_name, r.cv_text)

    if jd_id and session.jd_text.strip():
        store.add_document(jd_id, "jd", session.jd_name or "Job description", session.jd_text)