"""In-memory rate limiting for the agent endpoint.

A public demo that calls a paid API with the owner's key needs two limits:
per visitor (stop one person from hammering it) and a global daily cap (bound the bill).
In-memory is enough for a single-container demo; a multi-instance service would use Redis.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from datetime import date


class RateLimiter:
    def __init__(self, per_minute: int, daily_cap: int, clock=time.monotonic, today=date.today):
        self.per_minute = per_minute
        self.daily_cap = daily_cap
        self._clock, self._today = clock, today
        self._hits: dict[str, deque] = defaultdict(deque)
        self._day, self._day_count = today(), 0
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, str]:
        with self._lock:
            now = self._clock()
            if self._today() != self._day:
                self._day, self._day_count = self._today(), 0
            if self._day_count >= self.daily_cap:
                return False, "The demo has reached its daily question limit. Please come back tomorrow."
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False, f"Please wait a moment: at most {self.per_minute} questions per minute."
            q.append(now)
            self._day_count += 1
            return True, ""

    @property
    def remaining_today(self) -> int:
        return max(0, self.daily_cap - self._day_count)
