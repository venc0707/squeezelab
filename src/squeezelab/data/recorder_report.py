"""Отчёт по записанному рекордером (P01-T05): сколько записано, разрывы и сверки с биржей.

Три сверки отвечают на открытые вопросы; отчёт показывает числа и порогов приёмки не задаёт:

- объём: `buy_qty + sell_qty` за целую минуту против `volume` минутной свечи (единица `volume` и
  потери сделок);
- сторона агрессора: знак `buy_qty - sell_qty` против направления свечи;
- единица OI: наклон изменения сырого OI по изменению цены. Значение в USDT движется вместе с
  ценой (наклон около 1), значение в монетах или контрактах от цены напрямую не зависит.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

from squeezelab.data.models import Candle, format_ts
from squeezelab.data.recorder_core import MINUTE_MS
from squeezelab.data.recorder_store import read_events, read_funding, read_oi, read_trade_bars
from squeezelab.data.store import CandleStore

_OI_MAX_STEP_MS = 3 * MINUTE_MS
_OI_MIN_STEPS = 100


def _quantile(ordered: Sequence[float], q: float) -> float:
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _volume_lines(bars: list[dict[str, Any]], candles: dict[int, Candle]) -> list[str]:
    matched = [
        (bar, candles[bar["ts_min"]])
        for bar in bars
        if bar["complete"] and bar["ts_min"] in candles
    ]
    if not matched:
        return ["  нет общих целых минут: сначала выполни `squeezelab data sync --tf 1m`"]
    ratios = sorted(
        (bar["buy_qty"] + bar["sell_qty"]) / candle.v for bar, candle in matched if candle.v > 0
    )
    silent = sum(1 for bar, candle in matched if candle.v > 0 and not bar["buy_n"] + bar["sell_n"])
    lines = [f"  общих целых минут: {len(matched)}"]
    if ratios:
        within = sum(1 for r in ratios if abs(r - 1) <= 0.01) / len(ratios) * 100
        lines.append(
            f"  сделки / volume: медиана {_quantile(ratios, 0.5):.6f}, "
            f"5 % {_quantile(ratios, 0.05):.6f}, 95 % {_quantile(ratios, 0.95):.6f}; "
            f"в пределах 1 % от единицы: {within:.1f} % минут"
        )
    lines.append(f"  минут без сделок при volume > 0: {silent}")

    signs = [(bar["buy_qty"] - bar["sell_qty"]) * (candle.c - candle.o) for bar, candle in matched]
    decided = [s for s in signs if s != 0]
    if decided:
        same = sum(1 for s in decided if s > 0) / len(decided) * 100
        lines.append(
            f"  знак (buy - sell) совпал с направлением свечи: {same:.1f} % из {len(decided)} "
            "минут (заметно больше 50 %: правило m=true -> sell верно)"
        )
    return lines


def _oi_slope(rows: list[dict[str, Any]]) -> tuple[float | None, int]:
    """Наклон d ln(OI) по d ln(цена) по соседним опросам и число использованных шагов."""
    xs: list[float] = []
    ys: list[float] = []
    for a, b in pairwise(rows):
        if b["ts_local"] - a["ts_local"] > _OI_MAX_STEP_MS:
            continue
        if not (a["price"] and b["price"] and a["oi_raw"] > 0 and b["oi_raw"] > 0):
            continue
        xs.append(math.log(b["price"] / a["price"]))
        ys.append(math.log(b["oi_raw"] / a["oi_raw"]))
    if len(xs) < 2:
        return None, len(xs)
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    var = sum((x - mean_x) ** 2 for x in xs)
    if var == 0:
        return None, len(xs)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    return cov / var, len(xs)


def _event_lines(events: list[dict[str, Any]]) -> list[str]:
    gaps: dict[tuple[str, str], list[float]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    missing = 0
    for event in events:
        if event["type"] == "gap":
            gaps[(event.get("stream", "?"), event.get("reason", "?"))].append(
                float(event.get("duration_s", 0))
            )
        else:
            counts[event["type"]] += 1
        if event["type"] == "trade_id_gap":
            missing += int(event.get("missing_ids", 0))
    lines = [
        f"  разрыв {stream} ({reason}): {len(items)} шт, всего {sum(items):.0f} с, "
        f"самый длинный {max(items):.0f} с"
        for (stream, reason), items in sorted(gaps.items())
    ] or ["  разрывов нет"]
    lines.append(f"  пропущено id сделок: {missing}")
    remotes: dict[str, int] = defaultdict(int)
    for event in events:
        if event["type"] == "ws_reconnect":
            remotes[event.get("remote") or "?"] += 1
    if remotes:
        lines.append(
            "  обрывы отдельных соединений по адресам биржи: "
            + ", ".join(f"{ip}: {n}" for ip, n in sorted(remotes.items()))
        )
    if counts:
        lines.append("  прочее: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return lines


def build_report(
    data_dir: Path | str, symbol: str, start_ms: int | None = None, end_ms: int | None = None
) -> tuple[str, bool]:
    """Текст отчёта и признак, есть ли вообще записанные данные за период."""
    bars = read_trade_bars(data_dir, symbol, start_ms, end_ms)
    oi = read_oi(data_dir, symbol, start_ms, end_ms)
    funding = read_funding(data_dir, symbol, start_ms, end_ms)
    lines = [f"Отчёт рекордера: {symbol}"]

    lines.append("Сделки (минутные корзины):")
    if bars:
        first, last = bars[0]["ts_min"], bars[-1]["ts_min"]
        expected = (last - first) // MINUTE_MS + 1
        complete = sum(1 for bar in bars if bar["complete"])
        lines.append(f"  период: {format_ts(first)} .. {format_ts(last)}")
        lines.append(
            f"  минут в периоде {expected}: целых {complete} ({complete / expected * 100:.2f} %), "
            f"неполных {len(bars) - complete}, не записано {expected - len(bars)}"
        )
    else:
        lines.append("  нет данных")

    lines.append("Сверка с минутными свечами:")
    candles = (
        {
            c.ts_open: c
            for c in CandleStore(data_dir).read(
                symbol, "1m", bars[0]["ts_min"], bars[-1]["ts_min"] + MINUTE_MS
            )
        }
        if bars
        else {}
    )
    lines.extend(_volume_lines(bars, candles))

    lines.append("Открытый интерес:")
    if oi:
        lines.append(
            f"  опросов {len(oi)}, единица по настройке: {oi[-1]['oi_unit']}; "
            f"сырое значение: первое {oi[0]['oi_raw']:.2f}, последнее {oi[-1]['oi_raw']:.2f}"
        )
        slope, steps = _oi_slope(oi)
        if slope is None or steps < _OI_MIN_STEPS:
            lines.append(f"  наклон по цене: мало данных ({steps} шагов из {_OI_MIN_STEPS})")
        else:
            lines.append(
                f"  наклон по цене: {slope:.2f} по {steps} шагам (около 1: значение в USDT; "
                "около 0: в монетах или контрактах; судить по суткам записи и больше)"
            )
    else:
        lines.append("  нет данных")

    lines.append("Funding и mark price:")
    if funding:
        tail = funding[-1]
        lines.append(
            f"  опросов {len(funding)}; последний: mark {tail['mark_price']}, "
            f"ставка {tail['last_funding_rate']}"
        )
    else:
        lines.append("  нет данных")

    lines.append("События:")
    lines.extend(_event_lines(read_events(data_dir, start_ms, end_ms)))
    return "\n".join(lines), bool(bars or oi or funding)
