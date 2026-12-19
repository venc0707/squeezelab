"""Лимит частоты запросов к BingX с автоматическим замедлением (поправка B, P01-T06).

Скорость по умолчанию 4 запроса в секунду. Если биржа отвечает `code=100410` («повторите
позже») чаще `burst` раз за `window_s` секунд, скорость на `slow_s` секунд падает вдвое.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

RATE_LIMIT_CODE = "100410"


class AdaptiveRateLimiter:
    def __init__(
        self,
        per_second: float = 4.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        burst: int = 3,
        window_s: float = 60.0,
        slow_s: float = 300.0,
        on_slow: Callable[[float], None] = lambda _rate: None,
    ) -> None:
        if per_second <= 0:
            raise ValueError("per_second должен быть положительным")
        self._base = per_second
        self._clock = clock
        self._sleep = sleep
        self._burst = burst
        self._window_s = window_s
        self._slow_s = slow_s
        self._on_slow = on_slow
        self._errors: deque[float] = deque()
        self._slow_until = float("-inf")
        self._next_at: float | None = None

    @property
    def slowed(self) -> bool:
        return self._clock() < self._slow_until

    @property
    def rate(self) -> float:
        return self._base / 2 if self.slowed else self._base

    def wait(self) -> None:
        now = self._clock()
        interval = 1.0 / self.rate
        if self._next_at is None or now >= self._next_at:
            self._next_at = now + interval
        else:
            self._sleep(self._next_at - now)
            self._next_at += interval

    def note_error(self, exc: BaseException) -> bool:
        """Учитывает ошибку биржи; True, если из-за неё скорость снижена."""
        if str(getattr(exc, "code", "")) != RATE_LIMIT_CODE:
            return False
        now = self._clock()
        self._errors.append(now)
        while self._errors and now - self._errors[0] > self._window_s:
            self._errors.popleft()
        if len(self._errors) <= self._burst:
            return False
        was_slow = self.slowed
        self._slow_until = now + self._slow_s
        if not was_slow:
            self._on_slow(self._base / 2)
        return True
