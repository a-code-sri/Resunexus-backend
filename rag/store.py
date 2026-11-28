"""
Chunk store + hybrid retrieval (keyword BM25 + vector similarity, fused with
reciprocal-rank fusion), kept in memory.

Documents are identified by CONTENT id (the same id used by the score cache),
so the same resume is never embedded twice, whatever it is called.

Lifecycle
---------
add_document(id, ...)  no-op (just "touch") when the id is already indexed
retain(keep_ids)       drop every document not in `keep_ids`   (mark & sweep)
TTL / max-docs         safety nets so memory can never grow without bound
"""

import math
import os
import re
import threading
import time
from collections import Counter

from  rag.embedder import get_embedder, tokenize, np

CHUNK_CHARS = int(os.getenv("RAG_CHUNK_CHARS", "700"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
TTL_SECONDS = float(os.getenv("RAG_TTL_HOURS", "6")) * 3600
MAX_DOCS = int(os.getenv("RAG_MAX_DOCS", "500"))


def _windows(text: str, size: int, overlap: int):
    """Split one very long line into overlapping pieces on word boundaries."""
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut != -1 else end
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP):
    """Line-aware chunks of ~`size` chars with a little overlap between neighbours."""

    lines = []
    for line in (text or "").splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            continue
        lines.extend(_windows(line, size, overlap) if len(line) > size else [line])

    chunks, cur = [], ""

    for line in lines:
        if cur and len(cur) + 1 + len(line) > size:
            chunks.append(cur)
            tail = cur[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else ""
            # carry a little context over, but never grow past the chunk size
            cur = (tail + "\n" + line) if tail and len(tail) + 1 + len(line) <= size else line
        else:
            cur = (cur + "\n" + line) if cur else line

    if cur:
        chunks.append(cur)

    return chunks


class _Doc:
    __slots__ = ("kind", "name", "chunks", "tokens", "tokset", "matrix", "last_used")

    def __init__(self, kind, name, chunks, matrix):
        self.kind, self.name, self.chunks, self.matrix = kind, name, chunks, matrix
        self.tokens = [tokenize(c) for c in chunks]
        self.tokset = [frozenset(t) for t in self.tokens]
        self.last_used = time.monotonic()


class Hit:
    __slots__ = ("doc_id", "kind", "name", "chunk_idx", "text", "score")

    def __init__(self, doc_id, kind, name, chunk_idx, text, score):
        self.doc_id, self.kind, self.name = doc_id, kind, name
        self.chunk_idx, self.text, self.score = chunk_idx, text, score


class VectorStore:

    def __init__(self, embedder=None, ttl=TTL_SECONDS, max_docs=MAX_DOCS, clock=time.monotonic):
        self._embedder = embedder                  # None -> default backend, False -> keyword search only
        self._use_default_embedder = embedder is None
        self.ttl, self.max_docs, self._clock = ttl, max_docs, clock
        self._docs = {}
        self._lock = threading.Lock()
        self.embedded_count = 0          # how many documents were actually embedded (for tests/logs)

    @property
    def embedder(self):
        if self._use_default_embedder and self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder or None

    # ---------------------------------------------------------------- lifecycle
    def _purge(self):
        now = self._clock()
        for k in [k for k, d in self._docs.items() if now - d.last_used > self.ttl]:
            del self._docs[k]
        while len(self._docs) > self.max_docs:
            oldest = min(self._docs, key=lambda k: self._docs[k].last_used)
            del self._docs[oldest]

    def has(self, doc_id) -> bool:
        with self._lock:
            return doc_id in self._docs

    def add_document(self, doc_id, kind, name, text) -> bool:
        """Index a document. Returns True only if it was embedded now (not already there)."""

        with self._lock:
            doc = self._docs.get(doc_id)
            if doc is not None:                      # reuse: same content -> same vectors
                doc.last_used = self._clock()
                doc.name = name
                return False

        chunks = chunk_text(text)

        if not chunks:
            return False

        emb = self.embedder
        matrix = emb.embed(chunks) if emb is not None else None   # slow part, outside the lock

        with self._lock:
            if doc_id in self._docs:                 # someone indexed it meanwhile
                self._docs[doc_id].last_used = self._clock()
                return False
            doc = _Doc(kind, name, chunks, matrix)
            doc.last_used = self._clock()
            self._docs[doc_id] = doc
            self.embedded_count += 1
            self._purge()
            return True

    def retain(self, keep_ids):
        """Remove every document whose id is not in `keep_ids`. Returns removed ids."""

        keep = set(keep_ids)

        with self._lock:
            gone = [k for k in self._docs if k not in keep]
            for k in gone:
                del self._docs[k]
            self._purge()
            return gone

    def clear(self):
        with self._lock:
            self._docs.clear()

    def head(self, doc_id, n=1):
        """The first `n` chunks of a document (used when a question matches nothing)."""
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc is None:
                return []
            doc.last_used = self._clock()
            return [Hit(doc_id, doc.kind, doc.name, i, doc.chunks[i], 0.0)
                    for i in range(min(n, len(doc.chunks)))]

    def ids(self):
        with self._lock:
            return set(self._docs)

    def __len__(self):
        return len(self._docs)

    # ---------------------------------------------------------------- search
    def search(self, query, doc_ids=None, kinds=None, k=8, max_per_doc=3):
        """Best chunks for `query` (hybrid BM25 + vector, fused with RRF)."""

        with self._lock:
            self._purge()
            items = []   # (doc_id, doc, idx)
            for did, doc in self._docs.items():
                if doc_ids is not None and did not in doc_ids:
                    continue
                if kinds is not None and doc.kind not in kinds:
                    continue
                doc.last_used = self._clock()
                items.extend((did, doc, i) for i in range(len(doc.chunks)))

        if not items:
            return []

        rankings = []

        # ---- keyword ranking (BM25)
        q_terms = list(dict.fromkeys(tokenize(query)))
        if q_terms:
            n = len(items)
            avgdl = sum(len(d.tokens[i]) for _, d, i in items) / n or 1.0
            df = {t: sum(1 for _, d, i in items if t in d.tokset[i]) for t in q_terms}
            scores = []
            for pos, (_, d, i) in enumerate(items):
                tf, dl, s = Counter(d.tokens[i]), len(d.tokens[i]), 0.0
                for t in q_terms:
                    if tf[t] and df[t]:
                        idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                        s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * dl / avgdl))
                if s > 0:
                    scores.append((s, pos))
            rankings.append([p for _, p in sorted(scores, reverse=True)])

        # ---- vector ranking
        emb = self.embedder
        if emb is not None and np is not None and all(d.matrix is not None for _, d, _ in items):
            q = emb.embed([query])[0]
            by_doc, sims = {}, []
            for did, d, _ in items:
                if did not in by_doc:
                    by_doc[did] = d.matrix @ q
            for did, d, i in items:
                sims.append(float(by_doc[did][i]))
            order = sorted(range(len(items)), key=lambda p: sims[p], reverse=True)
            rankings.append([p for p in order if sims[p] > 0.05])

        # ---- reciprocal rank fusion
        fused = Counter()
        for ranking in rankings:
            for rank, pos in enumerate(ranking):
                fused[pos] += 1.0 / (60 + rank)

        hits, per_doc = [], Counter()

        for pos, score in fused.most_common():
            did, d, i = items[pos]
            if per_doc[did] >= max_per_doc:
                continue
            per_doc[did] += 1
            hits.append(Hit(did, d.kind, d.name, i, d.chunks[i], score))
            if len(hits) >= k:
                break

        return hits