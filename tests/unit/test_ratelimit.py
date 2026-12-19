"""Тесты лимитера частоты с автоматическим замедлением (поправка B, P01-T06)."""

from __future__ import annotations

import pytest

from squeezelab.data.bingx_rest import BingXAPIError
from squeezelab.data.ratelimit import AdaptiveRateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def limiter(clock: Clock, slowed: list[float] | None = None) -> AdaptiveRateLimiter:
    return AdaptiveRateLimiter(
        4.0,
        clock=clock,
        sleep=clock.sleep,
        on_slow=(slowed.append if slowed is not None else (lambda _rate: None)),
    )


def rate_limit_error() -> BingXAPIError:
    return BingXAPIError(100410, "busy")


def test_default_speed_is_four_requests_per_second() -> None:
    clock = Clock()
    lim = limiter(clock)
    for _ in range(9):
        lim.wait()
    assert clock.now == pytest.approx(2.0)  # 8 интервалов по 0,25 с
    assert lim.rate == 4.0


def test_series_of_rate_limit_errors_halves_the_speed_for_five_minutes() -> None:
    clock = Clock()
    slowed: list[float] = []
    lim = limiter(clock, slowed)
    for _ in range(3):  # «более 3 за минуту»: три ещё можно
        assert lim.note_error(rate_limit_error()) is False
        clock.now += 5
    assert lim.rate == 4.0
    assert lim.note_error(rate_limit_error()) is True
    assert slowed == [2.0]
    assert lim.rate == 2.0
    clock.now += 299
    assert lim.slowed
    clock.now += 2
    assert not lim.slowed
    assert lim.rate == 4.0


def test_slow_mode_really_spaces_requests_by_half_a_second() -> None:
    clock = Clock()
    lim = limiter(clock)
    for _ in range(4):
        lim.note_error(rate_limit_error())
    lim.wait()
    before = clock.now
    lim.wait()
    lim.wait()
    assert clock.now - before == pytest.approx(1.0)


def test_other_errors_and_old_errors_do_not_slow_down() -> None:
    clock = Clock()
    lim = limiter(clock)
    for _ in range(10):
        assert lim.note_error(BingXAPIError(100500, "internal")) is False
    assert lim.note_error(ValueError("x")) is False
    for _ in range(3):
        lim.note_error(rate_limit_error())
        clock.now += 30  # каждая следующая старше минуты на момент четвёртой
    clock.now += 60
    assert lim.note_error(rate_limit_error()) is False
    assert lim.rate == 4.0


def test_non_positive_speed_is_rejected() -> None:
    with pytest.raises(ValueError, match="положительным"):
        AdaptiveRateLimiter(0)
