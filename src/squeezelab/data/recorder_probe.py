"""Пробные запросы для P01-T04 и P01-T05: OI, funding, время биржи, контракты, поток сделок.

Факты об API (адреса, единицы, формат сообщений) подтверждаются реальным ответом, а не памятью
(правило 3 задания). Адреса REST ниже только КАНДИДАТЫ: проба пробует их по очереди и печатает,
какой ответил и что в ответе. WebSocket подписывается на `{пара}@trade`, понимает сжатые
(gzip) сообщения и отвечает на `Ping`; прокси из окружения не используются (BingX только напрямую).

Проба ничего не записывает на диск и не требует ключей.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from squeezelab.data.bingx_rest import (
    BingXAPIError,
    BingXError,
    BingXParseError,
    BingXPublicClient,
    unwrap_envelope,
)

DEFAULT_WS_URL = "wss://open-api-swap.bingx.com/swap-market"
EXCERPT_CHARS = 700
MAX_SAMPLES = 4
PAUSE_S = 0.3


@dataclass(frozen=True, slots=True)
class RestCandidate:
    name: str
    paths: tuple[str, ...]
    params: dict[str, str | int]
    note: str = ""


def build_rest_candidates(symbol: str) -> list[RestCandidate]:
    def both(tail: str) -> tuple[str, ...]:
        return (f"/openApi/swap/v2/{tail}", f"/openApi/swap/v3/{tail}")

    return [
        RestCandidate("server_time", both("server/time"), {}, "время биржи для проверки часов"),
        RestCandidate("open_interest", both("quote/openInterest"), {"symbol": symbol}, "OI"),
        RestCandidate(
            "premium_index",
            both("quote/premiumIndex"),
            {"symbol": symbol},
            "mark price, текущая и следующая ставка funding",
        ),
        RestCandidate("price", both("quote/price"), {"symbol": symbol}, "последняя цена"),
        RestCandidate("ticker", both("quote/ticker"), {"symbol": symbol}, "оборот за 24 часа"),
        RestCandidate(
            "funding_history",
            both("quote/fundingRate"),
            {"symbol": symbol, "limit": 30},
            "история funding (P01-T04)",
        ),
        RestCandidate("contracts", both("quote/contracts"), {}, "параметры контрактов"),
    ]


@dataclass
class RestProbeResult:
    name: str
    note: str
    path: str | None = None  # путь, который ответил с code=0
    http_status: int | None = None
    excerpt: str = ""
    highlights: dict[str, str] = field(default_factory=dict)
    tried: list[str] = field(default_factory=list)  # «путь: что вышло» для неудачных попыток
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.path is not None


def _excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    one_line = " ".join(text.split())
    return one_line[:limit] + ("…" if len(one_line) > limit else "")


def _find_symbol(data: object, symbol: str) -> dict[str, object] | None:
    """Запись пары: сам словарь или элемент списка с `symbol`."""
    if isinstance(data, dict):
        if data.get("symbol") in (None, symbol):
            return data
        return None
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("symbol") == symbol:
                return item
    return None


def _funding_intervals_hours(data: object) -> list[float]:
    """Расстояния между соседними расчётами funding в часах (уникальные значения)."""
    if not isinstance(data, list):
        return []
    times = sorted(
        int(item["fundingTime"])
        for item in data
        if isinstance(item, dict) and str(item.get("fundingTime", "")).lstrip("-").isdigit()
    )
    gaps = {round((b - a) / 3_600_000, 3) for a, b in pairwise(times)}
    return sorted(gaps)


def _highlights(name: str, data: object, symbol: str, now_ms: int) -> dict[str, str]:
    out: dict[str, str] = {}
    if name == "server_time" and isinstance(data, dict):
        for key, value in data.items():
            if str(value).isdigit() and len(str(value)) >= 12:
                out["часы биржи минус часы этой машины, мс"] = str(int(value) - now_ms)
                out["поле времени"] = key
    elif name == "funding_history":
        out["записей"] = str(len(data)) if isinstance(data, list) else "не список"
        gaps = _funding_intervals_hours(data)
        if gaps:
            out["интервалы между расчётами, ч"] = ", ".join(f"{g:g}" for g in gaps)
        if isinstance(data, list) and data and isinstance(data[0], dict):
            out["поля записи"] = ", ".join(data[0])
    elif name == "contracts":
        entry = _find_symbol(data, symbol)
        out["контрактов в ответе"] = str(len(data)) if isinstance(data, list) else "не список"
        out[f"запись {symbol}"] = (
            _excerpt(json.dumps(entry, ensure_ascii=False)) if entry else "нет"
        )
    else:
        entry = _find_symbol(data, symbol)
        if entry is not None:
            out["поля"] = ", ".join(f"{k}={v}" for k, v in entry.items())
        elif data is not None:
            out["тип данных"] = type(data).__name__
    return out


def probe_rest(
    client: BingXPublicClient,
    symbol: str,
    *,
    now_ms: Callable[[], int] = lambda: int(time.time() * 1000),
    sleep: Callable[[float], None] = time.sleep,
) -> list[RestProbeResult]:
    results: list[RestProbeResult] = []
    first = True
    for candidate in build_rest_candidates(symbol):
        result = RestProbeResult(candidate.name, candidate.note)
        results.append(result)
        for path in candidate.paths:
            if not first:
                sleep(PAUSE_S)
            first = False
            try:
                response = client.get(path, candidate.params)
            except BingXError as exc:
                result.tried.append(f"{path}: {type(exc).__name__}: {exc}")
                continue
            if response.status_code != 200:
                result.tried.append(f"{path}: HTTP {response.status_code}")
                continue
            try:
                payload = response.json()
                data = unwrap_envelope(payload)
            except ValueError:
                result.tried.append(f"{path}: ответ не JSON")
                continue
            except BingXAPIError as exc:
                result.tried.append(f"{path}: code={exc.code} {exc}")
                continue
            except BingXParseError as exc:
                result.tried.append(f"{path}: {exc}")
                continue
            result.path = path
            result.http_status = response.status_code
            result.excerpt = _excerpt(response.text)
            result.highlights = _highlights(candidate.name, data, symbol, now_ms())
            break
        if not result.ok:
            result.error = "ни один из адресов-кандидатов не ответил с code=0"
    return results


def render_rest(results: list[RestProbeResult]) -> list[str]:
    lines: list[str] = []
    for r in results:
        header = f"[{r.name}] {r.note}"
        if not r.ok:
            lines += [header, f"    НЕТ ОТВЕТА: {r.error}"]
            lines += [f"    пробовали: {t}" for t in r.tried]
            continue
        lines += [header, f"    адрес: {r.path} (HTTP {r.http_status})"]
        lines += [f"    раньше не подошли: {t}" for t in r.tried]
        lines.append(f"    ответ: {r.excerpt}")
        lines += [f"    {k}: {v}" for k, v in r.highlights.items()]
    return lines


# ------------------------------------------------------------------------- WebSocket


@dataclass
class WsProbeResult:
    url: str
    symbol: str
    seconds: float
    connected: bool = False
    error: str | None = None
    messages: int = 0
    binary: int = 0
    text: int = 0
    pings: int = 0
    trades: int = 0
    ack: str | None = None
    data_types: set[str] = field(default_factory=set)
    trade_keys: list[str] = field(default_factory=list)
    samples: list[str] = field(default_factory=list)
    first_trade_lag_ms: int | None = None

    @property
    def ok(self) -> bool:
        return self.connected and self.error is None


def decode_message(raw: str | bytes) -> str:
    """Сообщение BingX приходит сжатым (gzip); запасной вариант: обычный UTF-8."""
    if isinstance(raw, str):
        return raw
    try:
        return gzip.decompress(raw).decode("utf-8")
    except (OSError, EOFError, UnicodeDecodeError):
        return raw.decode("utf-8", errors="replace")


def _trade_items(payload: dict[str, object]) -> list[dict[str, object]]:
    data = payload.get("data")
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        return [data]
    return []


async def probe_ws(
    url: str,
    symbol: str,
    seconds: float,
    *,
    connect_timeout: float = 10.0,
    clock: Callable[[], float] = time.time,
) -> WsProbeResult:
    result = WsProbeResult(url, symbol, seconds)
    loop = asyncio.get_running_loop()
    try:
        # proxy=None: переменные HTTP(S)_PROXY не используются, BingX только напрямую.
        async with connect(
            url, proxy=None, open_timeout=connect_timeout, ping_interval=None, max_size=2**22
        ) as ws:
            result.connected = True
            await ws.send(
                json.dumps(
                    {"id": "squeezelab-probe", "reqType": "sub", "dataType": f"{symbol}@trade"}
                )
            )
            deadline = loop.time() + seconds
            while (remaining := deadline - loop.time()) > 0:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
                except TimeoutError:
                    break
                result.messages += 1
                if isinstance(raw, bytes):
                    result.binary += 1
                else:
                    result.text += 1
                text = decode_message(raw)
                if len(result.samples) < MAX_SAMPLES:
                    result.samples.append(_excerpt(text, 500))
                if text.strip().lower() == "ping":
                    result.pings += 1
                    await ws.send("Pong")
                    continue
                try:
                    payload = json.loads(text)
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue
                data_type = payload.get("dataType")
                if isinstance(data_type, str):
                    result.data_types.add(data_type)
                if isinstance(data_type, str) and data_type.endswith("@trade"):
                    items = _trade_items(payload)
                    result.trades += len(items)
                    if items and not result.trade_keys:
                        result.trade_keys = list(items[0])
                    stamp = items[0].get("T") if items else None
                    if result.first_trade_lag_ms is None and isinstance(stamp, int | float):
                        result.first_trade_lag_ms = int(clock() * 1000 - float(stamp))
                elif "code" in payload and result.ack is None:
                    result.ack = _excerpt(text, 300)
    except (OSError, TimeoutError, ConnectionClosed, WebSocketException) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    return result


def run_ws_probe(url: str, symbol: str, seconds: float) -> WsProbeResult:
    return asyncio.run(probe_ws(url, symbol, seconds))


def render_ws(result: WsProbeResult) -> list[str]:
    lines = [f"WebSocket {result.url}, подписка {result.symbol}@trade, {result.seconds:g} с"]
    if not result.connected:
        return [*lines, f"    НЕТ СОЕДИНЕНИЯ: {result.error}"]
    lines.append(
        f"    сообщений: {result.messages} (сжатых бинарных {result.binary}, текстовых "
        f"{result.text}); Ping от биржи: {result.pings}; сделок: {result.trades}"
    )
    if result.error:
        lines.append(f"    ОБРЫВ: {result.error}")
    if result.data_types:
        lines.append(f"    типы данных: {', '.join(sorted(result.data_types))}")
    if result.trade_keys:
        lines.append(f"    поля сделки: {', '.join(result.trade_keys)}")
    if result.first_trade_lag_ms is not None:
        lines.append(
            f"    часы этой машины минус время первой сделки: {result.first_trade_lag_ms} мс"
        )
    if result.ack:
        lines.append(f"    ответ на подписку: {result.ack}")
    lines += [f"    образец {i}: {s}" for i, s in enumerate(result.samples, start=1)]
    if result.trades == 0:
        lines.append("    сделок не пришло: для ликвидной пары это ненормально, пришлите образцы")
    return lines
