"""
In-memory store for the ORIGINAL uploaded files (resume PDFs/DOCX and the JD),
used for the preview panel and the download buttons.

* never sent to Groq and never written to the database
* freed when a resume leaves the leaderboard, on reset / new JD, on logout,
  after a time limit, or when the size cap is exceeded (oldest-used first)
* a Render restart empties it; the app then falls back to the extracted text
  (which IS saved with the session)
"""

import os
import threading
import time
from collections import OrderedDict

MAX_BYTES = int(float(os.getenv("FILE_STORE_MAX_MB", "150")) * 1024 * 1024)
TTL_SECONDS = float(os.getenv("FILE_STORE_TTL_HOURS", "12")) * 3600

CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def content_type_for(filename: str) -> str:
    ext = os.path.splitext(filename.lower())[1]
    return CONTENT_TYPES.get(ext, "application/octet-stream")


class FileStore:

    def __init__(self, max_bytes=MAX_BYTES, ttl=TTL_SECONDS, clock=time.monotonic):
        self.max_bytes, self.ttl, self._clock = max_bytes, ttl, clock
        self._files = OrderedDict()      # key -> (name, data, content_type, last_used)
        self._lock = threading.Lock()

    def _total(self):
        return sum(len(v[1]) for v in self._files.values())

    def _evict(self):
        now = self._clock()
        for k in [k for k, v in self._files.items() if now - v[3] > self.ttl]:
            del self._files[k]
        while self._files and self._total() > self.max_bytes:
            self._files.popitem(last=False)          # least recently used first

    def put(self, key, name, data: bytes, content_type=None):
        with self._lock:
            self._files[key] = (name, data, content_type or content_type_for(name), self._clock())
            self._files.move_to_end(key)
            self._evict()

    def get(self, key):
        """-> (name, data, content_type) or None"""
        with self._lock:
            self._evict()
            item = self._files.get(key)
            if item is None:
                return None
            self._files[key] = item[:3] + (self._clock(),)
            self._files.move_to_end(key)
            return item[:3]

    def keep_only(self, keys):
        keys = set(keys)
        with self._lock:
            for k in [k for k in self._files if k not in keys]:
                del self._files[k]

    def discard(self, key):
        with self._lock:
            self._files.pop(key, None)

    def clear(self):
        with self._lock:
            self._files.clear()

    def __len__(self):
        return len(self._files)


file_store = FileStore()