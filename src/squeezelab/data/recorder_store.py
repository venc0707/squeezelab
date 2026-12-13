"""Хранилище рекордера (P01-T05): сегменты, суточная компактация, события, состояние.

Раскладка внутри каталога данных:

    recorder/trades_1m/{пара}/{ГГГГ-ММ-ДД}.parquet   минутные корзины сделок
    recorder/oi/{пара}/{ГГГГ-ММ-ДД}.parquet          открытый интерес (опрос REST)
    recorder/funding/{пара}/{ГГГГ-ММ-ДД}.parquet     mark price и funding (опрос REST)
    recorder/{поток}/{пара}/_segments/{день}/*.parquet   свежие сегменты, ещё не слитые
    recorder/recorder_events.jsonl                   события (gap, start, stop, clock, ...)
    recorder/recorder_state.json                     сердцебиение для обнаружения падения
    recorder/recorder.lock                           замок: в каталог пишет только один рекордер

Запись всегда атомарна (временный файл рядом, fsync, `os.replace`). Рекордер пишет сегмент раз в
несколько минут, поэтому при падении теряются минуты, а не часы; раз в сутки сегменты дня
сливаются в один файл дня (после проверки чтением сегменты удаляются). Читает всё это единый API
`read_*`: он видит и файлы дней, и ещё не слитые сегменты, дубли по ключу схлопывает (позднее
побеждает). Данные автоматически не удаляются; исключение только слитые сегменты.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pyarrow as pa
import pyarrow.parquet as pq

_SYMBOL_RE = re.compile(r"^[A-Z0-9]+-[A-Z0-9]+$")
_DAY_FILE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})\.parquet$")

TRADES_SCHEMA = pa.schema(
    [
        ("ts_min", pa.int64()),  # начало минуты, мс UTC (время биржи)
        ("buy_qty", pa.float64()),  # объём агрессивных покупок, монет
        ("sell_qty", pa.float64()),  # объём агрессивных продаж, монет
        ("buy_notional", pa.float64()),  # то же в USDT (сумма цена*объём)
        ("sell_notional", pa.float64()),
        ("buy_n", pa.int64()),  # число сделок
        ("sell_n", pa.int64()),
        ("complete", pa.bool_()),  # минута записывалась целиком и без потерь
        ("ts_recv_last_ms", pa.int64()),  # когда по часам машины пришло последнее сообщение
    ]
)
OI_SCHEMA = pa.schema(
    [
        ("ts_local", pa.int64()),  # когда по часам машины получен ответ
        ("ts_exchange", pa.int64()),  # время из ответа биржи (может отсутствовать)
        ("oi_raw", pa.float64()),  # значение openInterest как отдала биржа
        ("oi_unit", pa.string()),  # в чём оно, по настройке recorder.oi_value_unit
        ("oi_qty", pa.float64()),  # OI в монетах (если единица известна)
        ("oi_notional", pa.float64()),  # OI в USDT (если единица известна)
        ("oi_qty_derived", pa.bool_()),  # oi_qty рассчитана, а не отдана биржей
        ("oi_notional_derived", pa.bool_()),
        ("price", pa.float64()),  # цена пересчёта
        ("price_kind", pa.string()),  # mark, last или none
    ]
)
FUNDING_SCHEMA = pa.schema(
    [
        ("ts_local", pa.int64()),
        ("ts_update", pa.int64()),  # updateTime из ответа
        ("mark_price", pa.float64()),
        ("index_price", pa.float64()),
        ("last_funding_rate", pa.float64()),  # поле lastFundingRate как есть
        ("next_funding_time", pa.int64()),
        ("funding_interval_h", pa.float64()),
    ]
)
STREAMS: dict[str, pa.Schema] = {
    "trades_1m": TRADES_SCHEMA,
    "oi": OI_SCHEMA,
    "funding": FUNDING_SCHEMA,
}
KEYS = {"trades_1m": "ts_min", "oi": "ts_local", "funding": "ts_local"}


class RecorderStoreError(Exception):
    pass


class RecorderBusyError(RecorderStoreError):
    """В этот каталог данных уже пишет другой рекордер."""


if sys.platform == "win32":
    import msvcrt

    def _lock_fd(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock_fd(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_fd(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_fd(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class InstanceLock:
    """Замок на каталог данных. ОС снимает его сама, если процесс упал."""

    def __init__(self, data_dir: Path | str) -> None:
        self.path = Path(data_dir) / "recorder" / "recorder.lock"
        self._handle: Any = None

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            handle.seek(0)
            _lock_fd(handle.fileno())
        except OSError as exc:
            handle.close()
            raise RecorderBusyError(
                f"другой рекордер уже пишет в {self.path.parent} "
                "(служба squeezelab-recorder или второе окно)"
            ) from exc
        self._handle = handle
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._handle is not None:
            self._handle.seek(0)
            _unlock_fd(self._handle.fileno())
            self._handle.close()
            self._handle = None


def day_of(ts_ms: int) -> date:
    return datetime.fromtimestamp(ts_ms / 1000, tz=UTC).date()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_table(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}")
    try:
        pq.write_table(table, tmp, compression="zstd")
        with tmp.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class CompactStats:
    day: date
    segments: int  # слито сегментов
    rows: int  # строк во всём файле дня после слияния


class SegmentStore:
    """Один поток рекордера: запись сегментов, слияние по дням и чтение."""

    def __init__(self, data_dir: Path | str, stream: str) -> None:
        if stream not in STREAMS:
            raise ValueError(f"поток {stream!r}: ожидается одно из {sorted(STREAMS)}")
        self.stream = stream
        self.schema = STREAMS[stream]
        self.key = KEYS[stream]
        self.root = Path(data_dir) / "recorder" / stream
        self._seq = 0

    # ------------------------------------------------------------------- пути

    def _symbol_dir(self, symbol: str) -> Path:
        if not _SYMBOL_RE.match(symbol):
            raise ValueError(f"символ {symbol!r}: ожидается вид BNB-USDT")
        return self.root / symbol

    def day_path(self, symbol: str, day: date) -> Path:
        return self._symbol_dir(symbol) / f"{day.isoformat()}.parquet"

    def segment_dir(self, symbol: str, day: date) -> Path:
        return self._symbol_dir(symbol) / "_segments" / day.isoformat()

    def segments(self, symbol: str, day: date) -> list[Path]:
        directory = self.segment_dir(symbol, day)
        if not directory.is_dir():
            return []
        return sorted(p for p in directory.glob("*.parquet") if ".tmp-" not in p.name)

    def pending_days(self, symbol: str) -> list[date]:
        base = self._symbol_dir(symbol) / "_segments"
        if not base.is_dir():
            return []
        days = []
        for entry in base.iterdir():
            try:
                day = date.fromisoformat(entry.name)
            except ValueError:
                continue
            if self.segments(symbol, day):
                days.append(day)
        return sorted(days)

    # ----------------------------------------------------------------- запись

    def append(self, symbol: str, rows: list[dict[str, Any]]) -> int:
        """Пишет строки новыми сегментами (по одному на день ключа). Возвращает число строк."""
        if not rows:
            return 0
        by_day: dict[date, list[dict[str, Any]]] = {}
        for row in rows:
            by_day.setdefault(day_of(int(row[self.key])), []).append(row)
        for day, day_rows in sorted(by_day.items()):
            first = min(int(r[self.key]) for r in day_rows)
            # Имя начинается со времени записи: порядок имён = порядок записи, поэтому при
            # одинаковом ключе в двух сегментах побеждает более поздняя запись.
            self._seq += 1
            name = f"{time.time_ns():020d}-{self._seq:06d}-{first:013d}-{uuid.uuid4().hex[:6]}"
            path = self.segment_dir(symbol, day) / f"{name}.parquet"
            _atomic_write_table(path, pa.Table.from_pylist(day_rows, schema=self.schema))
        return len(rows)

    def _read_file(self, path: Path) -> list[dict[str, Any]]:
        try:
            table = pq.read_table(path)
        except (OSError, pa.ArrowException) as exc:
            raise RecorderStoreError(f"{path}: не удалось прочитать ({exc})") from exc
        if not table.schema.equals(self.schema):
            raise RecorderStoreError(f"{path}: схема файла не совпадает с ожидаемой")
        rows: list[dict[str, Any]] = table.to_pylist()
        return rows

    def compact(self, symbol: str, day: date) -> CompactStats:
        """Сливает файл дня и его сегменты в один файл дня; сегменты удаляются после проверки."""
        segments = self.segments(symbol, day)
        merged: dict[int, dict[str, Any]] = {}
        path = self.day_path(symbol, day)
        if path.exists():
            for row in self._read_file(path):
                merged[int(row[self.key])] = row
        for segment in segments:
            for row in self._read_file(segment):
                merged[int(row[self.key])] = row
        if not merged:
            return CompactStats(day, 0, 0)
        rows = [merged[k] for k in sorted(merged)]
        _atomic_write_table(path, pa.Table.from_pylist(rows, schema=self.schema))
        check = {int(r[self.key]) for r in self._read_file(path)}
        if check != set(merged):
            raise RecorderStoreError(
                f"{path}: проверка после слияния не прошла, сегменты оставлены"
            )
        for segment in segments:
            segment.unlink()
        directory = self.segment_dir(symbol, day)
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
        return CompactStats(day, len(segments), len(rows))

    def compact_before(self, symbol: str, today: date) -> list[CompactStats]:
        """Сливает все дни раньше `today`, в которых остались сегменты."""
        return [self.compact(symbol, d) for d in self.pending_days(symbol) if d < today]

    # ------------------------------------------------------------------ чтение

    def read(
        self, symbol: str, start_ms: int | None = None, end_ms: int | None = None
    ) -> list[dict[str, Any]]:
        """Строки `[start_ms, end_ms)` по возрастанию ключа; дубли схлопнуты (позднее побеждает)."""
        directory = self._symbol_dir(symbol)
        if not directory.is_dir():
            return []
        first_day = day_of(start_ms) if start_ms is not None else None
        last_day = day_of(end_ms - 1) if end_ms is not None else None
        merged: dict[int, dict[str, Any]] = {}

        def wanted(day: date) -> bool:
            return (first_day is None or day >= first_day) and (last_day is None or day <= last_day)

        for path in sorted(directory.glob("*.parquet")):
            match = _DAY_FILE_RE.match(path.name)
            if match and wanted(date(int(match[1]), int(match[2]), int(match[3]))):
                for row in self._read_file(path):
                    merged[int(row[self.key])] = row
        for day in self.pending_days(symbol):
            if wanted(day):
                for segment in self.segments(symbol, day):
                    for row in self._read_file(segment):
                        merged[int(row[self.key])] = row
        keys = sorted(
            k
            for k in merged
            if (start_ms is None or k >= start_ms) and (end_ms is None or k < end_ms)
        )
        return [merged[k] for k in keys]


# --------------------------------------------------------------- единый API чтения


def read_trade_bars(
    data_dir: Path | str, symbol: str, start_ms: int | None = None, end_ms: int | None = None
) -> list[dict[str, Any]]:
    """Минутные корзины сделок (поле `complete` отличает целые минуты от неполных)."""
    return SegmentStore(data_dir, "trades_1m").read(symbol, start_ms, end_ms)


def read_oi(
    data_dir: Path | str, symbol: str, start_ms: int | None = None, end_ms: int | None = None
) -> list[dict[str, Any]]:
    return SegmentStore(data_dir, "oi").read(symbol, start_ms, end_ms)


def read_funding(
    data_dir: Path | str, symbol: str, start_ms: int | None = None, end_ms: int | None = None
) -> list[dict[str, Any]]:
    return SegmentStore(data_dir, "funding").read(symbol, start_ms, end_ms)


# ------------------------------------------------------------------------- события


class EventLog:
    """Журнал событий рекордера: по строке JSON на событие, каждая запись сбрасывается на диск."""

    def __init__(self, data_dir: Path | str) -> None:
        self.path = Path(data_dir) / "recorder" / "recorder_events.jsonl"

    def _ends_with_newline(self) -> bool:
        """Пустой или отсутствующий файл считается законченным; оборванная строка нет."""
        try:
            with self.path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    return True
                handle.seek(-1, os.SEEK_END)
                return handle.read(1) == b"\n"
        except FileNotFoundError:
            return True

    def append(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Если прошлая запись оборвалась на середине строки (падение), начинаем с новой строки:
        # иначе новое событие склеилось бы с обрывком и пропало при чтении.
        prefix = "" if self._ends_with_newline() else "\n"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(prefix + line)
            handle.flush()
            os.fsync(handle.fileno())


def _event_ms(event: dict[str, Any], key: str, default: int) -> int:
    value = event.get(key)
    return int(value) if value is not None else default


def read_events(
    data_dir: Path | str,
    start_ms: int | None = None,
    end_ms: int | None = None,
    types: set[str] | None = None,
) -> list[dict[str, Any]]:
    """События, пересекающие `[start_ms, end_ms)` (для gap по отрезку, для остальных по `ts_ms`).

    Битая строка (например, оборванная при падении) пропускается, остальные читаются.
    """
    path = EventLog(data_dir).path
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or "type" not in event:
            continue
        if types is not None and event["type"] not in types:
            continue
        first = _event_ms(event, "start_ms", _event_ms(event, "ts_ms", 0))
        last = _event_ms(event, "end_ms", _event_ms(event, "ts_ms", first))
        if (start_ms is not None and last < start_ms) or (end_ms is not None and first >= end_ms):
            continue
        events.append(event)
    return events


# ------------------------------------------------------------------------ состояние


@dataclass(frozen=True, slots=True)
class RecorderState:
    last_alive_ms: int  # последнее сердцебиение
    stopped_cleanly: bool  # завершён ли предыдущий запуск корректно (SIGTERM)
    stopped_at_ms: int | None = None
    flushed_ms: int | None = None  # последний полностью удачный сброс на диск
    open_gaps: tuple[dict[str, Any], ...] = ()  # разрывы, не закрытые на момент записи


def _state_path(data_dir: Path | str) -> Path:
    return Path(data_dir) / "recorder" / "recorder_state.json"


def save_state(data_dir: Path | str, state: RecorderState) -> None:
    payload = {
        "last_alive_ms": state.last_alive_ms,
        "stopped_cleanly": state.stopped_cleanly,
        "stopped_at_ms": state.stopped_at_ms,
        "flushed_ms": state.flushed_ms,
        "open_gaps": list(state.open_gaps),
    }
    _atomic_write_bytes(_state_path(data_dir), json.dumps(payload).encode("utf-8"))


def load_state(data_dir: Path | str) -> RecorderState | None:
    path = _state_path(data_dir)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return RecorderState(
            int(raw["last_alive_ms"]),
            bool(raw["stopped_cleanly"]),
            None if raw.get("stopped_at_ms") is None else int(raw["stopped_at_ms"]),
            None if raw.get("flushed_ms") is None else int(raw["flushed_ms"]),
            tuple(dict(g) for g in raw.get("open_gaps", ())),
        )
    except (ValueError, KeyError, TypeError):
        return None  # повреждённое состояние = «предыдущий запуск неизвестен»
