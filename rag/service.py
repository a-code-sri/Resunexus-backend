"""
Background indexing for the chatbot. Nothing here ever blocks grading or the
leaderboard: work is queued to ONE worker thread (so tasks run in order and
the sweep always runs after the indexing tasks queued before it).

Every document id is namespaced by user ("<user_id>|<content id>"), so one
user's chat can never retrieve another user's resumes.
"""

import logging
from concurrent.futures import ThreadPoolExecutor

from  processing.fingerprint import jd_doc_id, scoped_id
from  rag.store import VectorStore

store = VectorStore()

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-index")


def user_prefix(user_id):
    return scoped_id(user_id, "")


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        logging.exception("Background RAG task failed")


def index_document_async(user_id, doc_id, kind, name, text):
    """Queue embedding of a resume/JD. Already-indexed content is skipped by the store."""
    return _executor.submit(_safe, store.add_document, scoped_id(user_id, doc_id), kind, name, text)


def sweep_async(user_id, keep_ids):
    """Queue removal of this user's vectors that are not in `keep_ids` (frees memory)."""
    keep = {scoped_id(user_id, k) for k in keep_ids}
    return _executor.submit(_safe, store.retain, keep, user_prefix(user_id))


def clear_user(user_id):
    return _executor.submit(_safe, store.retain, set(), user_prefix(user_id))


def ensure_indexed(session, jd_id):
    """Safety net used by the chatbot: index anything still missing (e.g. after a restart)."""

    uid = session.user_id

    for r in session.results:
        if r.cv_text.strip():
            store.add_document(scoped_id(uid, r.cv_id), "cv", r.cv_name, r.cv_text)

    if jd_id and session.jd_text.strip():
        store.add_document(scoped_id(uid, jd_id), "jd", session.jd_name or "Job description", session.jd_text)