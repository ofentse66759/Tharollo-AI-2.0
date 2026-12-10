"""In-process rate limits for paid endpoints. Correct for a single instance; move to a shared store
(e.g. Redis) only if the API is scaled to several instances."""

from __future__ import annotations

import threading
import time
from collections import deque


class RateLimiter:
    def __init__(self, per_minute: int, per_day_per_client: int, per_day_total: int) -> None:
        self._limits = (per_minute, per_day_per_client, per_day_total)
        self._minute: dict[str, deque[float]] = {}
        self._day: dict[str, deque[float]] = {}
        self._total: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        per_minute, per_day, total = self._limits
        with self._lock:
            minute = self._prune(self._minute.setdefault(client, deque()), now - 60)
            day = self._prune(self._day.setdefault(client, deque()), now - 86_400)
            self._prune(self._total, now - 86_400)
            if len(minute) >= per_minute or len(day) >= per_day or len(self._total) >= total:
                return False
            minute.append(now)
            day.append(now)
            self._total.append(now)
            if len(self._day) > 10_000:  # bound memory: forget idle clients
                for key in [k for k, v in self._day.items() if not v]:
                    self._day.pop(key, None)
                    self._minute.pop(key, None)
            return True

    @staticmethod
    def _prune(window: deque[float], cutoff: float) -> deque[float]:
        while window and window[0] <= cutoff:
            window.popleft()
        return window
