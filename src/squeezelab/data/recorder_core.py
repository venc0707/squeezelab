"""Ядро рекордера (P01-T05): разбор сообщений, минутные корзины сделок, покрытие, OI, REST.

Правило стороны агрессора (проверено по реальным данным 2026-11-28 сопоставлением сделок с лучшими
bid и ask тикера): поле `m` сообщения значит «покупатель мейкер». `m=true`: сделка прошла по bid,
агрессор ПРОДАВЕЦ (sell); `m=false`: по ask, агрессор ПОКУПАТЕЛЬ (buy). Окончательно подтвердит
сверка суммы `buy_qty + sell_qty` за минуту с `volume` минутной свечи (приёмка P01-T05).

Минута берётся по времени биржи `T` сделки. Корзина финализируется с выдержкой (по умолчанию 5 с)
после конца минуты, чтобы поймать запоздавшие сообщения; сделка, пришедшая позже, в записанную
строку не добавляется, а считается (`late`). Минуты без покрытия (рекордер не был подключён) не
пишутся: их описывают события gap. Минута без сделок при полном покрытии пишется нулями с
`complete=true`; минута с неполным покрытием или с потерянными сделками (разрыв `t`) пишется с
`complete=false`.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from squeezelab.data.bingx_rest import (
    BingXHTTPError,
    BingXParseError,
    BingXPublicClient,
    unwrap_envelope,
)

MINUTE_MS = 60_000
OI_UNITS = ("usdt", "base", "contracts")


class TradeParseError(ValueError):
    """Сообщение похоже на сделки, но поля не разобрать."""


@dataclass(frozen=True, slots=True)
class Trade:
    trade_id: int
    qty: float
    price: float
    ts_ms: int
    buyer_is_maker: bool

    @property
    def aggressor(self) -> Literal["buy", "sell"]:
        return "sell" if self.buyer_is_maker else "buy"

    @property
    def minute(self) -> int:
        return self.ts_ms - self.ts_ms % MINUTE_MS


def parse_trade_message(text: str, symbol: str) -> list[Trade] | None:
    """Сделки из сообщения `{пара}@trade`; `None`, если это не сообщение со сделками."""
    try:
        payload = json.loads(text)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    data_type = payload.get("dataType")
    if not (isinstance(data_type, str) and data_type == f"{symbol}@trade"):
        return None
    items = payload.get("data")
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        raise TradeParseError(f"поле data не список и не объект: {type(items).__name__}")
    trades: list[Trade] = []
    for item in items:
        try:
            trades.append(
                Trade(
                    trade_id=int(item["t"]),
                    qty=float(item["q"]),
                    price=float(item["p"]),
                    ts_ms=int(item["T"]),
                    buyer_is_maker=_as_bool(item["m"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise TradeParseError(f"сделка не разобрана: {item!r} ({exc})") from exc
    return trades


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ValueError(f"ожидалось true или false, пришло {value!r}")


# -------------------------------------------------------------- минутные корзины


@dataclass(frozen=True, slots=True)
class TradeBar:
    ts_min: int
    buy_qty: float
    sell_qty: float
    buy_notional: float
    sell_notional: float
    buy_n: int
    sell_n: int
    complete: bool
    ts_recv_last_ms: int

    def as_row(self) -> dict[str, Any]:
        return {
            "ts_min": self.ts_min,
            "buy_qty": self.buy_qty,
            "sell_qty": self.sell_qty,
            "buy_notional": self.buy_notional,
            "sell_notional": self.sell_notional,
            "buy_n": self.buy_n,
            "sell_n": self.sell_n,
            "complete": self.complete,
            "ts_recv_last_ms": self.ts_recv_last_ms,
        }


@dataclass
class _Bucket:
    buy_qty: float = 0.0
    sell_qty: float = 0.0
    buy_notional: float = 0.0
    sell_notional: float = 0.0
    buy_n: int = 0
    sell_n: int = 0
    recv_last: int = 0
    incomplete: bool = False


@dataclass(frozen=True, slots=True)
class _Hole:
    """Ещё не полученные id и минуты, которым эти сделки могли принадлежать."""

    first_id: int
    last_id: int
    first_minute: int
    last_minute: int


@dataclass
class AggregatorStats:
    trades: int = 0
    duplicates: int = 0
    late: int = 0
    id_gaps: int = 0  # пропуски id, не заполнившиеся до закрытия минуты
    missing_ids: int = 0  # сколько id так и не пришло


AddResult = Literal["ok", "duplicate", "late"]


class TradeAggregator:
    """Копит сделки одной пары в минутные корзины и отдаёт готовые по прошествии выдержки."""

    def __init__(
        self, first_minute_ms: int, *, finalize_delay_ms: int = 5000, id_memory: int = 100_000
    ) -> None:
        if first_minute_ms % MINUTE_MS:
            raise ValueError("first_minute_ms должен лежать на границе минуты")
        self._next = first_minute_ms  # первая ещё не финализированная минута
        self._delay = finalize_delay_ms
        self._buckets: dict[int, _Bucket] = {}
        self._seen_order: deque[int] = deque()
        self._seen: set[int] = set()
        self._id_memory = id_memory
        self._last_id: int | None = None
        self._last_minute: int | None = None
        self._holes: list[_Hole] = []
        self.stats = AggregatorStats()

    @property
    def next_minute(self) -> int:
        return self._next

    def _remember(self, trade_id: int) -> None:
        self._seen.add(trade_id)
        self._seen_order.append(trade_id)
        if len(self._seen_order) > self._id_memory:
            self._seen.discard(self._seen_order.popleft())

    def mark_incomplete(self, minute_ms: int) -> None:
        """Минута записана не целиком (потеряны сделки, плохие часы): `complete=false`."""
        if minute_ms >= self._next:
            self._buckets.setdefault(minute_ms, _Bucket()).incomplete = True

    def add(self, trade: Trade, recv_ms: int) -> AddResult:
        if trade.trade_id in self._seen:
            self.stats.duplicates += 1
            return "duplicate"
        self._remember(trade.trade_id)
        if self._last_id is not None and trade.trade_id > self._last_id + 1:
            # Биржа присылает сделки не строго по порядку: это ещё не потеря. Решается при
            # закрытии минуты, которой пропущенные сделки могли принадлежать.
            first = self._next if self._last_minute is None else max(self._last_minute, self._next)
            hole = _Hole(self._last_id + 1, trade.trade_id - 1, first, trade.minute)
            if first > trade.minute:  # эти минуты уже записаны: ждать нечего
                self._count_loss(hole)
            else:
                self._holes.append(hole)
        elif self._last_id is not None and trade.trade_id < self._last_id:
            self._fill(trade.trade_id)
        if self._last_id is None or trade.trade_id > self._last_id:
            self._last_id = trade.trade_id
            self._last_minute = trade.minute
        if trade.minute < self._next:
            self.stats.late += 1
            return "late"
        bucket = self._buckets.setdefault(trade.minute, _Bucket())
        notional = trade.qty * trade.price
        if trade.aggressor == "buy":
            bucket.buy_qty += trade.qty
            bucket.buy_notional += notional
            bucket.buy_n += 1
        else:
            bucket.sell_qty += trade.qty
            bucket.sell_notional += notional
            bucket.sell_n += 1
        bucket.recv_last = max(bucket.recv_last, recv_ms)
        self.stats.trades += 1
        return "ok"

    def _fill(self, trade_id: int) -> None:
        """Опоздавшая сделка пришла: убирает её id из ожидаемых."""
        for index, hole in enumerate(self._holes):
            if hole.first_id <= trade_id <= hole.last_id:
                rest = [
                    replace(hole, first_id=low, last_id=high)
                    for low, high in ((hole.first_id, trade_id - 1), (trade_id + 1, hole.last_id))
                    if low <= high
                ]
                self._holes[index : index + 1] = rest
                return

    def _count_loss(self, hole: _Hole) -> None:
        self.stats.id_gaps += 1
        self.stats.missing_ids += hole.last_id - hole.first_id + 1

    def _close_holes(self, minute_ms: int) -> None:
        """Перед записью минуты: что так и не пришло, считается потерянным."""
        waiting: list[_Hole] = []
        for hole in self._holes:
            if hole.first_minute > minute_ms:
                waiting.append(hole)
                continue
            self._count_loss(hole)
            for minute in range(minute_ms, hole.last_minute + 1, MINUTE_MS):
                self.mark_incomplete(minute)
        self._holes = waiting

    def pop_ready(self, now_ms: int, covers: Callable[[int, int], bool]) -> list[TradeBar]:
        """Готовые строки за минуты, закончившиеся не позже `now_ms - выдержка`.

        `covers(начало, конец)` отвечает, был ли рекордер подключён всю минуту. Минута без сделок
        и без покрытия не возвращается (её описывает gap).
        """
        bars: list[TradeBar] = []
        while self._next + MINUTE_MS + self._delay <= now_ms:
            minute = self._next
            self._close_holes(minute)
            bucket = self._buckets.pop(minute, None)
            covered = covers(minute, minute + MINUTE_MS)
            if bucket is not None:
                bars.append(
                    TradeBar(
                        minute,
                        bucket.buy_qty,
                        bucket.sell_qty,
                        bucket.buy_notional,
                        bucket.sell_notional,
                        bucket.buy_n,
                        bucket.sell_n,
                        covered and not bucket.incomplete,
                        bucket.recv_last,
                    )
                )
            elif covered:
                bars.append(TradeBar(minute, 0.0, 0.0, 0.0, 0.0, 0, 0, True, 0))
            self._next += MINUTE_MS
        return bars


# -------------------------------------------------------------------------- покрытие


@dataclass
class CoverageTracker:
    """Когда рекордер был подключён и подписан (по часам машины, мс)."""

    _closed: list[tuple[int, int]] = field(default_factory=list)
    _open_since: int | None = None

    @property
    def connected(self) -> bool:
        return self._open_since is not None

    def connect(self, ts_ms: int) -> None:
        if self._open_since is None:
            self._open_since = ts_ms

    def disconnect(self, ts_ms: int) -> None:
        if self._open_since is not None:
            self._closed.append((self._open_since, max(self._open_since, ts_ms)))
            self._open_since = None

    def covers(self, start_ms: int, end_ms: int, now_ms: int) -> bool:
        """Весь отрезок `[start_ms, end_ms]` внутри одного непрерывного подключения."""
        if any(s <= start_ms and e >= end_ms for s, e in self._closed):
            return True
        return self._open_since is not None and self._open_since <= start_ms and now_ms >= end_ms

    def prune(self, before_ms: int) -> None:
        self._closed = [(s, e) for s, e in self._closed if e >= before_ms]


# ------------------------------------------------------------------------------ OI


@dataclass(frozen=True, slots=True)
class OiDerived:
    qty: float | None
    notional: float | None
    qty_derived: bool
    notional_derived: bool


def derive_oi(raw: float, price: float | None, unit: str) -> OiDerived:
    """OI в монетах и в USDT по настройке единицы значения биржи (`recorder.oi_value_unit`).

    То, что биржа отдала, переносится как есть, вторая величина считается по `price` и помечается
    расчётной. Для `contracts` размер контракта неизвестен, обе величины остаются пустыми (сырое
    значение всё равно записано).
    """
    if unit == "usdt":
        qty = raw / price if price else None
        return OiDerived(qty, raw, True, False)
    if unit == "base":
        notional = raw * price if price else None
        return OiDerived(raw, notional, False, True)
    return OiDerived(None, None, False, False)


@dataclass
class RestTracker:
    """Отслеживает серию неудачных опросов REST одного потока и описывает её разрывом."""

    stream: str
    symbol: str
    last_ok_ms: int | None = None
    first_fail_ms: int | None = None
    last_error: str = ""

    def fail(self, now_ms: int, error: str) -> None:
        if self.first_fail_ms is None:
            self.first_fail_ms = now_ms
        self.last_error = error

    def ok(self, now_ms: int) -> tuple[int, int, str] | None:
        """Успешный опрос. Если до него была серия сбоев, возвращает (начало, конец, ошибка)."""
        gap: tuple[int, int, str] | None = None
        if self.first_fail_ms is not None:
            start = self.last_ok_ms if self.last_ok_ms is not None else self.first_fail_ms
            gap = (start, now_ms, self.last_error)
        self.first_fail_ms = None
        self.last_error = ""
        self.last_ok_ms = now_ms
        return gap


# ----------------------------------------------------------------------------- REST


def _get_data(client: BingXPublicClient, path: str, params: dict[str, str | int]) -> Any:
    response = client.get(path, params)
    if response.status_code != 200:
        raise BingXHTTPError(response.status_code, response.text[:200])
    try:
        payload = response.json()
    except ValueError as exc:
        raise BingXParseError("ответ не JSON") from exc
    return unwrap_envelope(payload)


def _float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class OiSample:
    raw: float
    ts_exchange: int | None


def fetch_open_interest(client: BingXPublicClient, symbol: str) -> OiSample:
    data = _get_data(client, "/openApi/swap/v2/quote/openInterest", {"symbol": symbol})
    if not isinstance(data, dict):
        raise BingXParseError("openInterest: ожидался объект")
    raw = _float(data.get("openInterest"))
    if raw is None:
        raise BingXParseError("openInterest: нет числового поля openInterest")
    return OiSample(raw, _int(data.get("time")))


@dataclass(frozen=True, slots=True)
class PremiumSample:
    mark_price: float | None
    index_price: float | None
    last_funding_rate: float | None
    next_funding_time: int | None
    funding_interval_h: float | None
    ts_update: int | None


def fetch_premium(client: BingXPublicClient, symbol: str) -> PremiumSample:
    data = _get_data(client, "/openApi/swap/v2/quote/premiumIndex", {"symbol": symbol})
    if isinstance(data, list):
        data = next((x for x in data if isinstance(x, dict) and x.get("symbol") == symbol), None)
    if not isinstance(data, dict):
        raise BingXParseError("premiumIndex: ожидался объект с данными пары")
    sample = PremiumSample(
        _float(data.get("markPrice")),
        _float(data.get("indexPrice")),
        _float(data.get("lastFundingRate")),
        _int(data.get("nextFundingTime")),
        _float(data.get("fundingIntervalHours")),
        _int(data.get("updateTime")),
    )
    if sample.mark_price is None:
        raise BingXParseError("premiumIndex: нет числового поля markPrice")
    return sample


def fetch_last_price(client: BingXPublicClient, symbol: str) -> float:
    data = _get_data(client, "/openApi/swap/v2/quote/price", {"symbol": symbol})
    price = _float(data.get("price")) if isinstance(data, dict) else None
    if price is None:
        raise BingXParseError("price: нет числового поля price")
    return price


def fetch_server_time(client: BingXPublicClient) -> int:
    data = _get_data(client, "/openApi/swap/v2/server/time", {})
    value = _int(data.get("serverTime")) if isinstance(data, dict) else None
    if value is None:
        raise BingXParseError("server/time: нет поля serverTime")
    return value
