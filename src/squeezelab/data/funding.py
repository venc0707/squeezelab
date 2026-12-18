"""История funding BingX (P01-T04): разбор ответа, хранилище Parquet, загрузка окнами.

Эндпоинт `GET /openApi/swap/v2/quote/fundingRate` (проба 2026-11-28): записи
`{"symbol", "fundingRate": "0.00010000", "fundingTime": <мс>, "markPrice": "552.48"}`, новые
первыми. Как биржа применяет `startTime`, `endTime` и `limit` и какой предел ответа, проверяет
команда `bingx-probe-funding`; загрузка от этих деталей зависит минимально:

- запросы идут окнами по ~75 расчётов (меньше типичного предела ответа в 100 записей), у каждого
  окна заданы `startTime` и `endTime`, `limit` запрашивается максимальный;
- запись вне окна означает, что биржа игнорирует фильтры по времени: загрузка останавливается с
  понятной ошибкой, а не записывает чужие данные;
- повторы по границам окон отсеиваются по времени расчёта;
- по собранному ряду интервалы между расчётами и пропуски считаются по ДАННЫМ, а не по
  предположению; пропуски (в том числе из-за усечённого ответа) попадают в отчёт.

Хранилище: `{data_dir}/funding/{symbol}/{YYYY-MM}.parquet`, поля `ts` (время расчёта, мс UTC),
`rate`, `mark_price` (пусто, если биржа не прислала). Запись атомарная, слияние идемпотентное.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from squeezelab.data.bingx_rest import (
    BingXError,
    BingXHTTPError,
    BingXParseError,
    BingXPublicClient,
    unwrap_envelope,
)
from squeezelab.data.models import format_ts

FUNDING_PATH = "/openApi/swap/v2/quote/fundingRate"
LIMIT = 1000  # запрашиваемый предел ответа
WINDOW_SLOTS = 75  # расчётов в окне запроса
DEFAULT_INTERVAL_MS = 8 * 3_600_000
RETRY_DELAYS_S = (2.0, 5.0, 10.0)
GAP_FACTOR = 1.5  # разрыв больше полутора интервалов считается пропуском
MAX_HEAL_REQUESTS = 500
_SYMBOL_RE = re.compile(r"^[A-Z0-9]+-[A-Z0-9]+$")
_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})\.parquet$")

SCHEMA = pa.schema(
    [
        pa.field("ts", pa.int64(), nullable=False),
        pa.field("rate", pa.float64(), nullable=False),
        pa.field("mark_price", pa.float64(), nullable=True),
    ]
)


class FundingError(RuntimeError):
    """Ответ биржи или файл хранилища не соответствуют ожиданиям."""


@dataclass(frozen=True, slots=True)
class FundingRecord:
    ts: int  # время расчёта, мс UTC
    rate: float
    mark_price: float | None


def _float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise FundingError(f"поле {field_name}: неожиданный тип {type(value).__name__}")
    try:
        number = float(value)
    except ValueError:
        raise FundingError(f"поле {field_name}: не число ({value!r})") from None
    if number != number:
        raise FundingError(f"поле {field_name}: NaN")
    return number


def parse_funding(data: object, symbol: str) -> list[FundingRecord]:
    """Записи ответа в порядке ответа; чужие пары пропускаются, повторы схлопываются."""
    if not isinstance(data, list):
        raise FundingError(f"ожидался список записей, пришло {type(data).__name__}")
    records: dict[int, FundingRecord] = {}
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise FundingError(f"запись {index}: ожидался объект")
        if item.get("symbol") not in (None, symbol):
            continue
        if "fundingRate" not in item or "fundingTime" not in item:
            raise FundingError(f"запись {index}: нет fundingRate или fundingTime")
        ts = item["fundingTime"]
        if isinstance(ts, bool) or not isinstance(ts, (int, str)):
            raise FundingError(f"запись {index}: fundingTime неожиданного типа")
        mark = item.get("markPrice")
        records[int(ts)] = FundingRecord(
            int(ts),
            _float(item["fundingRate"], "fundingRate"),
            _float(mark, "markPrice") if mark not in (None, "") else None,
        )
    return list(records.values())  # порядок ответа сохраняется: проба показывает, какой он


def fetch_funding_page(
    client: BingXPublicClient,
    symbol: str,
    *,
    start_time: int | None = None,
    end_time: int | None = None,
    limit: int | None = LIMIT,
) -> list[FundingRecord]:
    params: dict[str, str | int] = {"symbol": symbol}
    if limit is not None:
        params["limit"] = limit
    if start_time is not None:
        params["startTime"] = start_time
    if end_time is not None:
        params["endTime"] = end_time
    response = client.get(FUNDING_PATH, params)
    if response.status_code != 200:
        raise BingXHTTPError(response.status_code, response.text[:200])
    try:
        payload = json.loads(response.text)
    except ValueError:
        raise BingXParseError(f"ответ не JSON: {response.text[:200]}") from None
    return parse_funding(unwrap_envelope(payload), symbol)


# --------------------------------------------------------------------------- хранилище


@dataclass(frozen=True, slots=True)
class FundingWrite:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    files_written: int = 0

    def __add__(self, other: FundingWrite) -> FundingWrite:
        return FundingWrite(
            self.added + other.added,
            self.updated + other.updated,
            self.unchanged + other.unchanged,
            self.files_written + other.files_written,
        )


def _month_of(ts_ms: int) -> tuple[int, int]:
    moment = datetime.fromtimestamp(ts_ms / 1000, tz=UTC)
    return moment.year, moment.month


class FundingStore:
    def __init__(self, data_dir: Path | str) -> None:
        self.root = Path(data_dir) / "funding"

    def symbol_dir(self, symbol: str) -> Path:
        if not _SYMBOL_RE.match(symbol):
            raise ValueError(f"символ {symbol!r}: ожидается вид BNB-USDT")
        return self.root / symbol

    def month_path(self, symbol: str, year: int, month: int) -> Path:
        return self.symbol_dir(symbol) / f"{year:04d}-{month:02d}.parquet"

    def files(self, symbol: str) -> list[Path]:
        directory = self.symbol_dir(symbol)
        if not directory.is_dir():
            return []
        return sorted(p for p in directory.iterdir() if _MONTH_RE.match(p.name))

    @staticmethod
    def _read(path: Path) -> dict[int, FundingRecord]:
        try:
            table = pq.read_table(path)
        except (OSError, pa.ArrowException) as exc:
            raise FundingError(f"{path}: файл не читается ({exc})") from exc
        if table.schema != SCHEMA:
            raise FundingError(f"{path}: схема не совпадает с ожидаемой")
        rows = table.to_pydict()
        return {
            ts: FundingRecord(ts, rate, mark)
            for ts, rate, mark in zip(rows["ts"], rows["rate"], rows["mark_price"], strict=True)
        }

    def read(
        self, symbol: str, start_ms: int | None = None, end_ms: int | None = None
    ) -> list[FundingRecord]:
        """Записи по времени расчёта; `end_ms` не включается."""
        merged: dict[int, FundingRecord] = {}
        for path in self.files(symbol):
            merged.update(self._read(path))
        return [
            merged[ts]
            for ts in sorted(merged)
            if (start_ms is None or ts >= start_ms) and (end_ms is None or ts < end_ms)
        ]

    def write(self, symbol: str, records: list[FundingRecord]) -> FundingWrite:
        by_month: dict[tuple[int, int], dict[int, FundingRecord]] = {}
        for record in records:
            by_month.setdefault(_month_of(record.ts), {})[record.ts] = record
        total = FundingWrite()
        for (year, month), incoming in sorted(by_month.items()):
            total += self._merge_month(self.month_path(symbol, year, month), incoming)
        return total

    def _merge_month(self, path: Path, incoming: dict[int, FundingRecord]) -> FundingWrite:
        existing = self._read(path) if path.exists() else {}
        added = updated = unchanged = 0
        for ts, record in incoming.items():
            if ts not in existing:
                added += 1
            elif existing[ts] == record:
                unchanged += 1
            else:
                updated += 1
        if added == 0 and updated == 0:
            return FundingWrite(unchanged=unchanged)
        merged = {**existing, **incoming}
        ordered = sorted(merged)
        table = pa.table(
            {
                "ts": pa.array(ordered, type=pa.int64()),
                "rate": pa.array([merged[t].rate for t in ordered], type=pa.float64()),
                "mark_price": pa.array([merged[t].mark_price for t in ordered], type=pa.float64()),
            },
            schema=SCHEMA,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
        try:
            pq.write_table(table, tmp, compression="zstd")
            with tmp.open("rb+") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return FundingWrite(added, updated, unchanged, files_written=1)


# ------------------------------------------------------------------------ анализ ряда


def interval_hours(records: list[FundingRecord]) -> Counter[float]:
    """Сколько раз встретился каждый интервал между соседними расчётами, в часах."""
    counts: Counter[float] = Counter()
    for a, b in pairwise(sorted(records, key=lambda r: r.ts)):
        counts[round((b.ts - a.ts) / 3_600_000, 3)] += 1
    return counts


def find_gaps(records: list[FundingRecord], interval_ms: int) -> list[tuple[int, int]]:
    """(последний расчёт перед пропуском, первый после) для разрывов больше 1,5 интервала."""
    ordered = sorted(records, key=lambda r: r.ts)
    return [(a.ts, b.ts) for a, b in pairwise(ordered) if b.ts - a.ts > interval_ms * GAP_FACTOR]


def dominant_interval_ms(records: list[FundingRecord]) -> int:
    counts = interval_hours(records)
    if not counts:
        return DEFAULT_INTERVAL_MS
    return int(counts.most_common(1)[0][0] * 3_600_000)


# --------------------------------------------------------------------------- загрузка


@dataclass(slots=True)
class FundingReport:
    symbol: str
    start_ms: int
    end_ms: int
    windows: int = 0
    requests: int = 0
    received: int = 0
    write: FundingWrite = field(default_factory=FundingWrite)
    retries: int = 0
    last_retry_error: str = ""
    heal_requests: int = 0  # запросов докачки краёв и пропусков
    stored: list[FundingRecord] = field(default_factory=list)  # ряд периода после загрузки

    @property
    def intervals(self) -> Counter[float]:
        return interval_hours(self.stored)

    @property
    def gaps(self) -> list[tuple[int, int]]:
        return find_gaps(self.stored, dominant_interval_ms(self.stored))


def _fetch_with_retries(
    client: BingXPublicClient,
    symbol: str,
    start: int,
    end: int,
    report: FundingReport,
    sleep: Callable[[float], None],
) -> list[FundingRecord]:
    for delay in (*RETRY_DELAYS_S, None):
        try:
            report.requests += 1
            return fetch_funding_page(client, symbol, start_time=start, end_time=end)
        except BingXError as exc:
            if delay is None:
                raise
            report.retries += 1
            report.last_retry_error = f"{type(exc).__name__}: {exc}"
            sleep(delay)
    raise AssertionError("недостижимо")  # pragma: no cover


def download_funding(
    client: BingXPublicClient,
    store: FundingStore,
    symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    interval_ms: int = DEFAULT_INTERVAL_MS,
    window_slots: int = WINDOW_SLOTS,
    wait: Callable[[], None] = lambda: None,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = lambda _: None,
) -> FundingReport:
    """Загружает расчёты `[start_ms, end_ms]` окнами и сохраняет их; ошибки API пробрасываются."""
    if end_ms <= start_ms:
        raise ValueError("конец периода не позже начала")
    report = FundingReport(symbol, start_ms, end_ms)
    window_ms = window_slots * interval_ms
    cursor = start_ms
    while cursor <= end_ms:
        window_end = min(cursor + window_ms, end_ms)
        wait()
        # Запрос шире окна на 1 мс с обеих сторон: включительность границ у биржи не
        # проверена, а в хранилище идёт только то, что внутри окна.
        records = _fetch_with_retries(client, symbol, cursor - 1, window_end + 1, report, sleep)
        report.windows += 1
        slack = interval_ms
        outside = [r for r in records if not cursor - slack <= r.ts <= window_end + slack]
        if outside:
            raise FundingError(
                f"в ответе на окно {format_ts(cursor)} .. {format_ts(window_end)} есть записи "
                f"вне окна (например {format_ts(outside[0].ts)}): биржа не применяет "
                "startTime и endTime; запусти bingx-probe-funding"
            )
        inside = [r for r in records if cursor <= r.ts <= window_end]
        report.received += len(inside)
        if inside:
            report.write += store.write(symbol, inside)
        progress(
            f"  {symbol}: окно {report.windows}: {format_ts(cursor)} .. {format_ts(window_end)}, "
            f"записей {len(inside)}"
        )
        cursor = window_end + 1
    _heal(client, store, symbol, start_ms, interval_ms, report, wait, sleep)
    report.stored = store.read(symbol, start_ms, end_ms + 1)
    return report


def _heal(
    client: BingXPublicClient,
    store: FundingStore,
    symbol: str,
    start_ms: int,
    interval_ms: int,
    report: FundingReport,
    wait: Callable[[], None],
    sleep: Callable[[float], None],
) -> None:
    """Докачивает то, что мог отрезать усечённый ответ: раннюю часть и дыры внутри ряда.

    Если биржа отдаёт только N новых записей окна, старые остаются за пределами ответа.
    Докачка повторяет запрос по оставшемуся промежутку, пока он не опустеет. Промежуток, на
    который биржа ничего не ответила, считается отсутствующим и остаётся в отчёте как пропуск.
    """
    unfilled: set[tuple[int, int]] = set()
    for _ in range(MAX_HEAL_REQUESTS):
        stored = store.read(symbol, start_ms, report.end_ms + 1)
        if not stored:
            return
        targets: list[tuple[int, int]] = []  # искомые записи строго между границами
        if stored[0].ts - start_ms > interval_ms:
            targets.append((start_ms - 1, stored[0].ts))
        targets.extend(find_gaps(stored, dominant_interval_ms(stored)))
        target = next((t for t in targets if t not in unfilled), None)
        if target is None:
            return
        low, high = target
        wait()
        records = _fetch_with_retries(client, symbol, low, high, report, sleep)
        report.heal_requests += 1
        fresh = [r for r in records if low < r.ts < high]
        if not fresh:
            unfilled.add(target)
            continue
        report.write += store.write(symbol, fresh)
        report.received += len(fresh)


def render_report(report: FundingReport) -> list[str]:
    lines = [
        f"{report.symbol}: {format_ts(report.start_ms)} .. {format_ts(report.end_ms)}",
        f"  окон: {report.windows}, запросов: {report.requests}, "
        f"принято записей: {report.received}",
        f"  запись: новых {report.write.added}, обновлено {report.write.updated}, "
        f"без изменений {report.write.unchanged}, файлов записано {report.write.files_written}",
    ]
    if report.heal_requests:
        lines.append(f"  докачка краёв и пропусков: запросов {report.heal_requests}")
    if report.retries:
        lines.append(
            f"  повторов запросов после временных ошибок: {report.retries} "
            f"(последняя: {report.last_retry_error})"
        )
    stored = report.stored
    if not stored:
        return [*lines, "  в хранилище за период записей нет"]
    lines.append(
        f"  в хранилище за период: {len(stored)}; первый расчёт {format_ts(stored[0].ts)}, "
        f"последний {format_ts(stored[-1].ts)}"
    )
    counts = report.intervals
    shown = ", ".join(f"{hours:g} ч: {n}" for hours, n in sorted(counts.items()))
    lines.append(f"  интервалы между расчётами по данным: {shown or 'нет пар соседних'}")
    gaps = report.gaps
    if gaps:
        preview = "; ".join(f"{format_ts(a)} -> {format_ts(b)}" for a, b in gaps[:5])
        lines.append(f"  ПРОПУСКИ: {len(gaps)} (первые: {preview})")
    else:
        lines.append("  пропусков нет")
    return lines
