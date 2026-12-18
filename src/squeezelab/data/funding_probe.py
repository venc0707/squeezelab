"""Проба эндпоинта истории funding (P01-T04): как биржа применяет limit, startTime и endTime.

Ничего не пишет на диск и не требует ключей. Результат записывается в docs/bingx_api_notes.md
с пометкой «проверено запросом».
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from squeezelab.data.bingx_rest import BingXError, BingXPublicClient
from squeezelab.data.funding import (
    DEFAULT_INTERVAL_MS,
    FundingRecord,
    dominant_interval_ms,
    fetch_funding_page,
    interval_hours,
)
from squeezelab.data.models import format_ts

DAY_MS = 86_400_000
PAUSE_S = 0.3
EARLY_START = datetime(2019, 1, 1, tzinfo=UTC)


def describe(records: list[FundingRecord]) -> str:
    if not records:
        return "0 записей"
    if len(records) == 1:
        return f"1 запись: {format_ts(records[0].ts)}"
    first, last = records[0].ts, records[-1].ts
    order = "по убыванию времени" if first > last else "по возрастанию времени"
    return f"{len(records)} записей, {order}: {format_ts(first)} .. {format_ts(last)}"


def probe_funding(
    client: BingXPublicClient,
    symbol: str,
    *,
    now_ms: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    lines = [f"Проба истории funding: {symbol}"]

    def step(label: str, **params: int | None) -> list[FundingRecord] | None:
        sleep(PAUSE_S)
        try:
            records = fetch_funding_page(client, symbol, **params)
        except BingXError as exc:
            lines.append(f"  {label}: ОШИБКА {type(exc).__name__}: {exc}")
            return None
        except Exception as exc:  # неожиданная форма ответа: проба должна дойти до конца
            lines.append(f"  {label}: НЕ РАЗОБРАНО {type(exc).__name__}: {exc}")
            return None
        lines.append(f"  {label}: {describe(records)}")
        return records

    default = step("без параметров (кроме symbol)", limit=None)
    step("limit=1", limit=1)
    step("limit=100", limit=100)
    big = step("limit=1000", limit=1000)
    step("limit=5000", limit=5000)
    step("только startTime = сейчас минус 30 суток", start_time=now - 30 * DAY_MS)
    step("только endTime = сейчас минус 30 суток", end_time=now - 30 * DAY_MS)
    step(
        "startTime и endTime: окно 30 суток назад",
        start_time=now - 60 * DAY_MS,
        end_time=now - 30 * DAY_MS,
    )

    sample = default or big or []
    if len(sample) >= 5:
        interval = dominant_interval_ms(sample)
        settlement = sorted(r.ts for r in sample)[len(sample) // 2]
        lines.append(f"  границы на расчёте {format_ts(settlement)}:")
        step("    [S, S]", start_time=settlement, end_time=settlement)
        step(
            "    [S+1, S+интервал-1]", start_time=settlement + 1, end_time=settlement + interval - 1
        )
        step("    [S-1, S+1]", start_time=settlement - 1, end_time=settlement + 1)
        step(
            "    [S+1, S+интервал] (конец на следующем расчёте)",
            start_time=settlement + 1,
            end_time=settlement + interval,
        )
    early = step(
        "startTime = 2019-01-01, limit=1000 (самые ранние записи, если биржа так отвечает)",
        start_time=int(EARLY_START.timestamp() * 1000),
        limit=1000,
    )
    if early:
        lines.append(f"  самая ранняя запись в ответе: {format_ts(min(r.ts for r in early))}")

    series = big or early or default or []
    if series:
        counts = interval_hours(sorted(series, key=lambda r: r.ts))
        shown = ", ".join(f"{h:g} ч: {n}" for h, n in sorted(counts.items()))
        lines.append(f"  интервалы между расчётами в ответе: {shown or 'нет пар соседних'}")
        lines.append(
            f"  ставки: от {min(r.rate for r in series):.8f} до {max(r.rate for r in series):.8f}"
        )
    return lines


def default_interval_ms() -> int:
    return DEFAULT_INTERVAL_MS
