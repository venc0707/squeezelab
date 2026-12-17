"""Диагностика данных рекордера (P01-T08): отклонения объёма от свечей и единица OI.

Только читает записанное рекордером и минутные свечи, ничего не пишет и рекордер не меняет.

Объём. Сделки минуты `buy_qty + sell_qty` сравниваются с `volume` минутной свечи. Часть минут
расходится больше допуска; отчёт показывает, ПОХОЖЕ ли это на сдвиг объёма между соседними
минутами (у биржи и у нас границы минуты чуть разные) или на потерю сделок:

- сдвиг между минутами даёт отрицательную связь соседних отклонений, а на окнах в 5 и 15 минут
  отклонения почти исчезают;
- потеря даёт смещение в одну сторону, которое окнами не лечится, и подтверждается счётчиком
  опоздавших сделок (`trade_stats`).

OI. Единица `openInterest` определяется по связи минутных изменений сырого значения с изменением
цены: значение в USDT равно «количество * цена», его изменение содержит изменение цены (наклон 1),
значение в монетах от цены не зависит (наклон 0). Итог по наклону с его погрешностью.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from squeezelab.data.models import Candle, format_ts
from squeezelab.data.recorder_core import MINUTE_MS
from squeezelab.data.recorder_store import read_events, read_oi, read_trade_bars
from squeezelab.data.store import CandleStore

TOLERANCE = 0.01  # допуск сверки объёма, доля
WINDOWS_MIN = (5, 15)
SECOND_BINS = ((0, 40), (40, 55), (55, 60), (60, math.inf))  # секунда прихода последней сделки
OI_MAX_STEP_MS = 3 * MINUTE_MS
OI_MIN_STEPS = 100
LAGS = (-2, -1, 0, 1, 2)


# ------------------------------------------------------------------------- статистика


def quantile(ordered: Sequence[float], q: float) -> float:
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return sxy / math.sqrt(sxx * syy)


def slope_with_error(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float] | None:
    """Наклон прямой y = a + b*x и его стандартная ошибка."""
    n = len(xs)
    if n < 4:
        return None
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    a = my - b * mx
    residual = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys, strict=True)) / (n - 2)
    return b, math.sqrt(residual / sxx)


def _pct(value: float) -> str:
    return f"{value * 100:+.3f} %"


def _share(part: int, whole: int) -> str:
    return f"{part / whole * 100:.2f} %" if whole else "нет данных"


def _fmt(value: float | None, digits: int = 3) -> str:
    return "нет данных" if value is None else f"{value:.{digits}f}"


# ----------------------------------------------------------------------------- объём


@dataclass(frozen=True, slots=True)
class Minute:
    ts: int
    qty: float  # buy_qty + sell_qty
    vol: float  # volume свечи
    delta: float  # buy_qty - sell_qty
    last_second: float | None  # на какой секунде минуты пришла последняя сделка

    @property
    def d(self) -> float:
        return self.qty / self.vol - 1

    @property
    def error(self) -> float:
        return self.qty - self.vol


def match_minutes(bars: list[dict[str, Any]], candles: dict[int, Candle]) -> list[Minute]:
    result = []
    for bar in bars:
        candle = candles.get(bar["ts_min"])
        if not bar["complete"] or candle is None or candle.v <= 0:
            continue
        recv = bar["ts_recv_last_ms"]
        result.append(
            Minute(
                bar["ts_min"],
                bar["buy_qty"] + bar["sell_qty"],
                candle.v,
                bar["buy_qty"] - bar["sell_qty"],
                (recv - bar["ts_min"]) / 1000 if recv > 0 else None,
            )
        )
    return result


def _windows(minutes: list[Minute], size: int) -> list[list[Minute]]:
    """Выровненные окна из `size` подряд идущих минут; неполные окна пропускаются."""
    groups: dict[int, list[Minute]] = defaultdict(list)
    for minute in minutes:
        groups[minute.ts // (size * MINUTE_MS)].append(minute)
    return [g for g in groups.values() if len(g) == size]


def _late_trades(events: list[dict[str, Any]]) -> tuple[int, int, int]:
    """(сделок, опоздавших, повторов) за период: суммируются приросты счётчиков каждого запуска."""
    previous: dict[str, tuple[int, int, int]] = {}
    totals = [0, 0, 0]
    for event in sorted(events, key=lambda e: e.get("ts_ms", 0)):
        if event.get("type") != "trade_stats":
            continue
        now = (int(event["trades"]), int(event["late"]), int(event["duplicates"]))
        last = previous.get(event["symbol"], (0, 0, 0))
        for i in range(3):
            totals[i] += now[i] - last[i] if now[i] >= last[i] else now[i]  # сброс при перезапуске
        previous[event["symbol"]] = now
    return totals[0], totals[1], totals[2]


def volume_lines(minutes: list[Minute], events: list[dict[str, Any]]) -> list[str]:
    lines = ["Объём: сделки минуты против volume свечи"]
    if len(minutes) < 30:
        return [*lines, f"  мало данных: общих целых минут {len(minutes)}"]
    out = [m for m in minutes if abs(m.d) > TOLERANCE]
    lines.append(
        f"  общих целых минут {len(minutes)}; вне допуска {TOLERANCE * 100:g} %: {len(out)} "
        f"({_share(len(out), len(minutes))})"
    )
    ds = sorted(m.d for m in minutes)
    total_bias = sum(m.qty for m in minutes) / sum(m.vol for m in minutes) - 1
    lines.append(
        f"  смещение всех минут: среднее {_pct(mean(ds))}, медиана {_pct(quantile(ds, 0.5))}; "
        f"суммарно по объёму {_pct(total_bias)}"
    )
    if out:
        od = sorted(m.d for m in out)
        below = sum(1 for m in out if m.d < 0)
        lines.append(
            f"  вне допуска: занижено {below}, завышено {len(out) - below}; "
            f"min {_pct(od[0])}, max {_pct(od[-1])}"
        )
        lines.append(
            "  процентили 1/5/50/95/99: "
            + " / ".join(_pct(quantile(od, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99))
        )

    lines.append("  по секунде прихода последней сделки минуты:")
    seconds = [m for m in minutes if m.last_second is not None]
    for low, high in SECOND_BINS:
        group = [m for m in seconds if low <= (m.last_second or 0) < high]
        label = f"{low:g}-{high:g} с" if high != math.inf else f"{low:g} с и позже"
        if group:
            bad = sum(1 for m in group if abs(m.d) > TOLERANCE)
            lines.append(
                f"    {label}: минут {len(group)}, вне допуска {_share(bad, len(group))}, "
                f"среднее {_pct(mean([m.d for m in group]))}"
            )

    by_ts = {m.ts: m for m in minutes}
    pairs = [(m, by_ts[m.ts + MINUTE_MS]) for m in minutes if m.ts + MINUTE_MS in by_ts]
    corr = pearson([a.d for a, _ in pairs], [b.d for _, b in pairs])
    lines.append(
        f"  связь отклонения минуты с отклонением следующей (пар {len(pairs)}): {_fmt(corr)}"
    )
    flags = [abs(m.d) > TOLERANCE for m in minutes]
    ordered = sorted(minutes, key=lambda m: m.ts)
    adjacent = sum(
        1
        for a, b in pairwise(ordered)
        if b.ts - a.ts == MINUTE_MS and abs(a.d) > TOLERANCE and abs(b.d) > TOLERANCE
    )
    rate = sum(flags) / len(flags)
    expected = rate * rate * len(pairs)
    lines.append(
        f"  соседние минуты вне допуска подряд: {adjacent}, при независимости ожидалось "
        f"{expected:.1f}"
    )
    hours: dict[int, list[bool]] = defaultdict(list)
    for m in minutes:
        hours[(m.ts // 3_600_000) % 24].append(abs(m.d) > TOLERANCE)
    worst = sorted(hours.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))[:3]
    lines.append(
        "  самые плохие часы UTC: "
        + ", ".join(f"{h:02d}:00 ({_share(sum(f), len(f))})" for h, f in worst)
    )

    window_shares: dict[int, float] = {}
    for size in WINDOWS_MIN:
        wins = _windows(minutes, size)
        if not wins:
            continue
        wd = sorted(sum(m.qty for m in w) / sum(m.vol for m in w) - 1 for w in wins)
        bad = sum(1 for v in wd if abs(v) > TOLERANCE)
        window_shares[size] = bad / len(wd)
        lines.append(
            f"  окна {size} мин ({len(wins)} шт): вне допуска {_share(bad, len(wd))}; "
            f"5/50/95 %: " + " / ".join(_pct(quantile(wd, q)) for q in (0.05, 0.5, 0.95))
        )

    flip = sum(1 for m in minutes if abs(m.error) > abs(m.delta))
    rel = sorted(abs(m.error) / m.vol for m in minutes)
    lines.append(
        f"  влияние на дельту: ошибка объёма за минуту, медиана {rel[len(rel) // 2] * 100:.3f} % "
        f"и 95 % {quantile(rel, 0.95) * 100:.3f} % от объёма; ошибка больше самой дельты (знак "
        f"дельты мог бы смениться) в {_share(flip, len(minutes))} минут"
    )
    wins15 = _windows(minutes, 15)
    if wins15:
        flip15 = sum(
            1 for w in wins15 if abs(sum(m.error for m in w)) > abs(sum(m.delta for m in w))
        )
        lines.append(f"  то же на окнах 15 минут: {_share(flip15, len(wins15))}")

    trades, late, duplicates = _late_trades(events)
    lines.append(
        f"  опоздавшие сделки (пришли после закрытия минуты и отброшены): {late} из {trades} "
        f"({_share(late, trades)}); повторов от второго соединения {duplicates}"
    )
    lines.append("  вывод по правилам отчёта:")
    lines.extend(f"    {text}" for text in _volume_verdict(corr, window_shares, ds, late, trades))
    return lines


def _volume_verdict(
    corr: float | None,
    window_shares: dict[int, float],
    ds: list[float],
    late: int,
    trades: int,
) -> list[str]:
    result = []
    out_rate = sum(1 for d in ds if abs(d) > TOLERANCE) / len(ds)
    shift = (
        corr is not None
        and corr < -0.2
        and window_shares.get(15) is not None
        and window_shares[15] < out_rate * 0.25
    )
    if shift:
        result.append(
            "похоже на сдвиг объёма между соседними минутами: отклонения соседних минут "
            "противоположны, а на окнах 15 минут почти исчезают; сделки не теряются"
        )
    bias = mean(ds)
    if bias < -0.002 and late > 0:
        result.append(f"есть и потеря: среднее смещение {_pct(bias)} при {late} опоздавших сделках")
    if not result:
        result.append("причина по этим данным не определена; смотри числа выше")
    return result


# ------------------------------------------------------------------------------- OI


def _oi_steps(
    rows: list[dict[str, Any]], prices: list[float | None]
) -> tuple[list[float], list[float], list[float]]:
    """По соседним опросам: изменение ln цены, ln сырого OI и ln рассчитанного oi_qty."""
    xs: list[float] = []
    ys: list[float] = []
    qs: list[float] = []
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        pa, pb = prices[i - 1], prices[i]
        if b["ts_local"] - a["ts_local"] > OI_MAX_STEP_MS or not pa or not pb:
            continue
        if a["oi_raw"] <= 0 or b["oi_raw"] <= 0:
            continue
        xs.append(math.log(pb / pa))
        ys.append(math.log(b["oi_raw"] / a["oi_raw"]))
        qa, qb = a["oi_qty"], b["oi_qty"]
        qs.append(math.log(qb / qa) if qa and qb and qa > 0 and qb > 0 else 0.0)
    return xs, ys, qs


def _oi_block(label: str, xs: list[float], ys: list[float], qs: list[float]) -> list[str]:
    lines = [f"  {label}: шагов {len(xs)}"]
    fit = slope_with_error(xs, ys)
    if fit is None or len(xs) < OI_MIN_STEPS:
        return [*lines, f"    мало данных (нужно не меньше {OI_MIN_STEPS} шагов)"]
    slope, error = fit
    lines.append(
        f"    корреляция изменения OI и цены {_fmt(pearson(xs, ys))}; наклон {slope:.2f} "
        f"± {2 * error:.2f} (95 %)"
    )
    adjusted = [y - x for x, y in zip(xs, ys, strict=True)]
    lines.append(
        f"    разброс изменений: сырой OI {mean([y * y for y in ys]) ** 0.5 * 100:.4f} %, "
        f"OI минус цена {mean([a * a for a in adjusted]) ** 0.5 * 100:.4f} % "
        "(меньше у того, что ближе к количеству без цены)"
    )
    lines.append(f"    корреляция изменения рассчитанного oi_qty и цены: {_fmt(pearson(xs, qs))}")
    if abs(slope - 1) <= 2 * error and abs(slope) > 2 * error:
        verdict = "значение в USDT (наклон совпал с 1, а не с 0)"
    elif abs(slope) <= 2 * error and abs(slope - 1) > 2 * error:
        verdict = "значение в монетах или контрактах (наклон совпал с 0, а не с 1)"
    else:
        verdict = (
            "не определяется по наклону (не совпал ни с 0, ни с 1, либо слишком большая ошибка)"
        )
    lines.append(f"    вывод по наклону: {verdict}")
    return lines


def oi_lines(
    rows: list[dict[str, Any]], candles: dict[int, Candle], bars: list[dict[str, Any]]
) -> list[str]:
    lines = ["Открытый интерес: единица значения"]
    rows = sorted(rows, key=lambda r: r["ts_local"])
    if len(rows) < 10:
        return [*lines, f"  мало данных: опросов {len(rows)}"]
    lines.append(
        f"  опросов {len(rows)}, единица по настройке: {rows[-1]['oi_unit']}; "
        f"сырое значение: первое {rows[0]['oi_raw']:.2f}, последнее {rows[-1]['oi_raw']:.2f}"
    )
    whole = sum(1 for r in rows if float(r["oi_raw"]).is_integer())
    lines.append(f"  целых значений: {_share(whole, len(rows))} (контракты были бы целыми)")

    recorded = [r["price"] if r["price"] and r["price"] > 0 else None for r in rows]
    xs, ys, qs = _oi_steps(rows, recorded)
    lines.extend(_oi_block("цена из записи (mark или last на момент опроса)", xs, ys, qs))

    by_minute = []
    for r in rows:
        candle = candles.get(r["ts_local"] // MINUTE_MS * MINUTE_MS - MINUTE_MS)
        by_minute.append(candle.c if candle else None)
    xs2, ys2, qs2 = _oi_steps(rows, by_minute)
    lines.extend(_oi_block("цена закрытия предыдущей минутной свечи", xs2, ys2, qs2))

    if len(xs) >= OI_MIN_STEPS:
        shifted = []
        for lag in LAGS:
            a = xs[max(0, lag) : len(xs) + min(0, lag)]
            b = ys[max(0, -lag) : len(ys) + min(0, -lag)]
            shifted.append(f"{lag:+d}: {_fmt(pearson(a, b))}")
        lines.append(
            "  корреляция изменения OI с ценой, взятой на k шагов опроса позже (устаревшая цена "
            "даёт пик не в 0): " + "; ".join(shifted)
        )

    if bars:
        notional = sum(b["buy_notional"] + b["sell_notional"] for b in bars if b["complete"])
        minutes = sum(1 for b in bars if b["complete"])
        if minutes >= 60 and notional > 0:
            daily = notional / minutes * 1440
            med_raw = sorted(r["oi_raw"] for r in rows)[len(rows) // 2]
            med_price = sorted(p for p in recorded if p)[len([p for p in recorded if p]) // 2]
            lines.append(
                f"  по масштабу: дневной оборот по сделкам {daily:,.0f} USDT; "
                f"медиана OI как USDT {med_raw:,.0f} (в {med_raw / daily:.2f} оборота), "
                f"как BNB {med_raw * med_price:,.0f} USDT "
                f"(в {med_raw * med_price / daily:.0f} оборота)"
            )
    return lines


# --------------------------------------------------------------------------- сборка


def build_diagnose(
    data_dir: Path | str, symbol: str, start_ms: int | None = None, end_ms: int | None = None
) -> tuple[list[str], bool]:
    """Строки отчёта и признак, что данных хватило хотя бы на одну часть."""
    bars = read_trade_bars(data_dir, symbol, start_ms, end_ms)
    oi = read_oi(data_dir, symbol, start_ms, end_ms)
    events = read_events(data_dir, start_ms, end_ms)
    first = bars[0]["ts_min"] if bars else (oi[0]["ts_local"] if oi else None)
    last = bars[-1]["ts_min"] if bars else (oi[-1]["ts_local"] if oi else None)
    lines = [f"Диагностика данных рекордера: {symbol}"]
    if first is None or last is None:
        return [*lines, "  нет записанных данных за период"], False
    lines.append(f"Период: {format_ts(first)} .. {format_ts(last)}")
    candles = {
        c.ts_open: c
        for c in CandleStore(data_dir).read(symbol, "1m", first - 2 * MINUTE_MS, last + MINUTE_MS)
    }
    if not candles:
        lines.append("Минутных свечей за период нет: сначала `squeezelab data sync --tf 1m`")
    lines.append("")
    lines.extend(volume_lines(match_minutes(bars, candles), events))
    lines.append("")
    lines.extend(oi_lines(oi, candles, bars))
    return lines, True
