"""
One in-memory CurrentSession PER USER (keyed by the user id in the login token).

The old code had a single global session that every request overwrote, so two
people using the app at once would have mixed up each other's JD, resumes and
saved data. Now every request and every queue job works on its own user's
session, loaded from that user's data in MongoDB the first time it is needed.
"""

import asyncio
import os
import time

from  models.app_models import CurrentSession
from  database_service.session_sync import load_session

IDLE_SECONDS = float(os.getenv("SESSION_IDLE_SECONDS", "3600"))


class SessionManager:

    def __init__(self):
        self._sessions = {}
        self._locks = {}

    async def get(self, user_id: str, email: str = "") -> CurrentSession:

        session = self._sessions.get(user_id)

        if session is None:

            lock = self._locks.setdefault(user_id, asyncio.Lock())

            async with lock:                       # two requests -> load only once
                session = self._sessions.get(user_id)

                if session is None:
                    session = CurrentSession(user_id=user_id, email=email, authenticated=True)
                    await load_session(session)
                    self._sessions[user_id] = session

        if email:
            session.email = email

        session.last_active = time.time()

        return session

    def peek(self, user_id: str):
        return self._sessions.get(user_id)

    def drop(self, user_id: str):
        self._sessions.pop(user_id, None)

    def user_ids(self):
        return list(self._sessions)

    async def evict_idle(self, queue):
        """Free memory of users who left (never while they have work in progress)."""

        now = time.time()

        for uid, s in list(self._sessions.items()):
            if (now - s.last_active > IDLE_SECONDS
                    and not s.status.processing
                    and not s.dirty_ids
                    and not await queue.has_active(uid)):
                self._sessions.pop(uid, None)


sessions = SessionManager()