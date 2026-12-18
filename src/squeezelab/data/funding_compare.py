"""Смысл поля `lastFundingRate` из `premiumIndex` (P01-T04): сверка рекордера с историей выплат.

Две гипотезы:

- «последняя выплаченная»: значение меняется только в момент расчёта и после него равно выплате;
- «текущая прогнозная»: значение меняется внутри интервала и к расчёту сходится к выплате.

Отчёт показывает числа по каждому расчёту за период записи рекордера и вывод по правилам.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import pairwise
from statistics import median
from typing import Any

from squeezelab.data.funding import FundingRecord, dominant_interval_ms
from squeezelab.data.models import format_ts

NEAR_MS = 5 * 60_000  # окно вокруг расчёта для «до» и «после»
EQUAL = 1e-9
MIN_SETTLEMENTS = 3


def _equal(a: float | None, b: float | None, tolerance: float = EQUAL) -> bool:
    return a is not None and b is not None and abs(a - b) <= tolerance


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole * 100:.0f} %)" if whole else "нет данных"


def compare_funding(history: list[FundingRecord], rows: list[dict[str, Any]]) -> list[str]:
    lines = ["Смысл lastFundingRate: рекордер (premiumIndex) против истории выплат"]
    rows = sorted(rows, key=lambda r: r["ts_local"])
    if len(rows) < 10 or len(history) < 2:
        return [*lines, f"  мало данных: опросов {len(rows)}, расчётов в истории {len(history)}"]
    interval = dominant_interval_ms(history)
    by_ts = {r.ts: r for r in history}
    times = [r["ts_local"] for r in rows]
    first, last = times[0], times[-1]
    settlements = [r for r in history if first <= r.ts <= last]
    lines.append(
        f"  период записи {format_ts(first)} .. {format_ts(last)}; опросов {len(rows)}; "
        f"расчётов за период {len(settlements)}; интервал по истории {interval / 3_600_000:g} ч, "
        f"funding_interval_h из ответа: "
        + ", ".join(f"{v:g}" for v in sorted({r["funding_interval_h"] for r in rows}))
    )
    if len(settlements) < MIN_SETTLEMENTS:
        lines.append(f"  расчётов меньше {MIN_SETTLEMENTS}: вывод недостаточно обоснован")

    pre_pay = pre_prev = post_pay = post_prev = total = 0
    table = []
    for record in settlements:
        pre_i = bisect_left(times, record.ts) - 1
        post_i = bisect_left(times, record.ts)
        pre = rows[pre_i] if pre_i >= 0 and record.ts - times[pre_i] <= NEAR_MS else None
        post = rows[post_i] if post_i < len(rows) and times[post_i] - record.ts <= NEAR_MS else None
        prev = by_ts.get(record.ts - interval)
        total += 1
        pre_rate = pre["last_funding_rate"] if pre else None
        post_rate = post["last_funding_rate"] if post else None
        prev_rate = prev.rate if prev else None
        pre_pay += _equal(pre_rate, record.rate)
        pre_prev += _equal(pre_rate, prev_rate)
        post_pay += _equal(post_rate, record.rate)
        post_prev += _equal(post_rate, prev_rate)
        table.append(
            f"    {format_ts(record.ts)}: выплата {record.rate:.8f}, прошлая "
            f"{'нет' if prev_rate is None else f'{prev_rate:.8f}'}; в ответе до расчёта "
            f"{'нет' if pre_rate is None else f'{pre_rate:.8f}'}, после "
            f"{'нет' if post_rate is None else f'{post_rate:.8f}'}"
        )
    lines.append("  по расчётам:")
    lines.extend(table[:12])
    if len(table) > 12:
        lines.append(f"    ... ещё {len(table) - 12}")
    lines.append(f"  ответ ДО расчёта равен выплате этого расчёта: {_share(pre_pay, total)}")
    lines.append(f"  ответ ДО расчёта равен выплате прошлого расчёта: {_share(pre_prev, total)}")
    lines.append(f"  ответ ПОСЛЕ расчёта равен выплате этого расчёта: {_share(post_pay, total)}")
    lines.append(
        f"  ответ ПОСЛЕ расчёта равен выплате прошлого расчёта: {_share(post_prev, total)}"
    )

    grid = sorted(r.ts for r in history)
    distinct_per_interval = []
    for a, b in pairwise(grid):
        if a >= first and b <= last and b - a <= interval * 1.5:
            values = {
                round(r["last_funding_rate"], 10)
                for r in rows[bisect_left(times, a) : bisect_right(times, b - 1)]
            }
            if values:
                distinct_per_interval.append(len(values))
    if distinct_per_interval:
        single = sum(1 for n in distinct_per_interval if n == 1)
        lines.append(
            f"  разных значений внутри интервала: медиана {median(distinct_per_interval):g}; "
            f"интервалов с одним значением {_share(single, len(distinct_per_interval))}"
        )

    changes = [
        (times[i], rows[i]["last_funding_rate"])
        for i in range(1, len(rows))
        if rows[i]["last_funding_rate"] != rows[i - 1]["last_funding_rate"]
    ]
    near = 0
    for moment, _ in changes:
        index = bisect_right(grid, moment) - 1
        if index >= 0 and moment - grid[index] <= 2 * 60_000:
            near += 1
    lines.append(
        f"  смен значения за период: {len(changes)}; из них в первые 2 минуты после расчёта: "
        f"{_share(near, len(changes))}"
    )

    updates = sum(
        1
        for r in rows
        if (i := bisect_right(grid, r["ts_local"]) - 1) >= 0 and r["ts_update"] == grid[i]
    )
    lines.append(f"  updateTime равен времени последнего расчёта: {_share(updates, len(rows))}")
    origin = grid[0] % interval
    next_ok = sum(
        1
        for r in rows
        if r["next_funding_time"]
        == (r["ts_local"] - origin) // interval * interval + interval + origin
    )
    lines.append(
        f"  nextFundingTime совпал с ближайшим расчётом по сетке: {_share(next_ok, len(rows))}"
    )
    diffs = [
        abs(r["mark_price"] / by_ts[s.ts].mark_price - 1)
        for s in settlements
        if by_ts[s.ts].mark_price
        and (pre_i := bisect_left(times, s.ts) - 1) >= 0
        and (r := rows[pre_i])["mark_price"]
    ]
    if diffs:
        lines.append(
            f"  mark price ответа до расчёта против markPrice в истории: медиана отличия "
            f"{median(diffs) * 100:.3f} %"
        )

    lines.append("  вывод по правилам отчёта:")
    lines.append(f"    {_verdict(total, post_pay, pre_pay, distinct_per_interval)}")
    return lines


def _verdict(total: int, post_pay: int, pre_pay: int, distinct_per_interval: list[int]) -> str:
    if total < MIN_SETTLEMENTS:
        return "данных мало (меньше трёх расчётов), смысл не определён"
    constant = bool(distinct_per_interval) and median(distinct_per_interval) <= 1
    if post_pay / total >= 0.9 and constant:
        return (
            "последняя выплаченная ставка: после расчёта равна выплате и до следующего "
            "расчёта не меняется"
        )
    varies = bool(distinct_per_interval) and median(distinct_per_interval) >= 3
    if varies and pre_pay / total >= 0.5:
        return "текущая прогнозная ставка: меняется внутри интервала и к расчёту сходится к выплате"
    return "по этим данным не определён: ответ не совпал ни с одной из двух гипотез, см. числа выше"
