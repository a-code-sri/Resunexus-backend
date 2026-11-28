"""
Text -> vector. Two interchangeable backends:

* HashingEmbedder (default): dependency-free "feature hashing" of words,
  word pairs and character trigrams. Fast, tiny, no model download, good for
  keyword-style matching ("Kubernetes", "led a team"), but it does NOT
  understand synonyms.
* FastEmbedder (optional): a real semantic model through `fastembed`
  (ONNX, runs locally and free). Enable with `pip install fastembed`
  (EMBEDDING_BACKEND=auto picks it up) or set EMBEDDING_BACKEND=fastembed.
  Needs a model download (~70-130 MB) and some extra RAM.

If numpy is not installed there are no vectors at all and retrieval falls
back to keyword (BM25) search only.
"""

import logging
import os
import re
import threading
import zlib

try:
    import numpy as np
except ImportError:                      # vectors disabled, BM25 still works
    np = None

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-/]*")

STOPWORDS = frozenset(
    "a an the and or of to in on at for with by is are was were be been being "
    "this that these those as from it its into over under per via we our you your "
    "he she they their his her i me my".split()
)


def tokenize(text: str):
    out = []
    for tok in _TOKEN.findall((text or "").lower()):
        tok = tok.rstrip(".-/")
        if len(tok) > 1 and tok not in STOPWORDS:
            out.append(tok)
    return out


def _normalize_rows(m):
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:

    name = "hash-v1"

    def __init__(self, dim=1024):
        self.dim = dim

    def _add(self, vec, feature, weight):
        h = zlib.crc32(feature.encode("utf-8"))
        vec[h % self.dim] += weight if (h >> 16) & 1 else -weight

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = {}
            for i, t in enumerate(toks):
                feats[t] = feats.get(t, 0) + 1
                if len(t) >= 5:                                  # develop ~ developer ~ development
                    for j in range(len(t) - 2):
                        g = "#" + t[j:j + 3]
                        feats[g] = feats.get(g, 0) + 0.25
                if i + 1 < len(toks):
                    b = t + " " + toks[i + 1]
                    feats[b] = feats.get(b, 0) + 0.5
            for f, c in feats.items():
                self._add(out[row], f, 1.0 + np.log(c) if c >= 1 else c)
        return _normalize_rows(out)


class FastEmbedder:

    def __init__(self, model_name):
        from fastembed import TextEmbedding          # optional dependency
        self.model = TextEmbedding(model_name=model_name)
        self.name = f"fastembed:{model_name}"

    def embed(self, texts):
        arr = np.asarray(list(self.model.embed(list(texts))), dtype=np.float32)
        return _normalize_rows(arr)


_embedder = None
_resolved = False
_lock = threading.Lock()


def get_embedder():
    """The configured embedder, or None when numpy is unavailable."""

    global _embedder, _resolved

    with _lock:
        if _resolved:
            return _embedder

        _resolved = True

        if np is None:
            logging.warning("numpy not installed: chat retrieval uses keyword search only")
            return None

        backend = os.getenv("EMBEDDING_BACKEND", "auto").lower()
        model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

        if backend in ("auto", "fastembed"):
            try:
                _embedder = FastEmbedder(model)
                logging.info("Embeddings: %s", _embedder.name)
                return _embedder
            except Exception as exc:
                if backend == "fastembed":
                    logging.warning("fastembed unavailable (%s); using hashing embeddings", exc)

        _embedder = HashingEmbedder()
        logging.info("Embeddings: %s", _embedder.name)
        return _embedder