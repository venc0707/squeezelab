"""Отбор пар для пула (P01-T06): оборот, возраст листинга, глубина истории, предложение.

Команда `data pairs` формирует `pairs_proposal.md` и больше ничего не делает: список пар
утверждает пользователь (решение D-06), `config/symbols.yaml` и загрузка истории после этого.

Как строится список:

1. `GET /openApi/swap/v2/quote/contracts`: контракты, статус «торгуется», расчёт в USDT,
   `launchTime` (возраст листинга). Контракты не из криптовалют (индексы, акции, сырьё, валюты по
   префиксу NCCO/NCFX/NCSI/NCSK) исключаются и показываются в предложении отдельно.
2. Оборот за 24 часа (`quoteVolume`) из `quote/ticker`: одним запросом на все пары, если биржа так
   отвечает, иначе по паре.
3. Для кандидатов по убыванию оборота измеряется глубина истории (самая ранняя свеча,
   `find_history_start`) для 1m, нативного 15m, 1h, 4h, 1d. Пара принимается, если глубина 1m не
   меньше `min_depth_days` плюс прогрев (500 баров 15m), и по остальным ТФ есть данные.
4. Измерение идёт, пока не набрано `top` принятых пар; результаты глубины кэшируются в JSON на
   сутки, чтобы прерванный запуск продолжался, а не начинался заново.

Ограничение (обязательная оговорка): список строится по контрактам, существующим СЕГОДНЯ.
Делистингованные пары в него не входят, поэтому в истории есть survivorship bias (смещение
выжившего): результаты на этом пуле оптимистичнее реальных.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from squeezelab.data.bingx_rest import (
    BingXError,
    BingXHTTPError,
    BingXParseError,
    BingXPublicClient,
    unwrap_envelope,
)
from squeezelab.data.downloader import RETRY_DELAYS_S, RetryingClient, RetryTally
from squeezelab.data.history import find_history_start
from squeezelab.data.models import format_ts, tf_to_ms
from squeezelab.data.ratelimit import AdaptiveRateLimiter

CONTRACTS_PATH = "/openApi/swap/v2/quote/contracts"
TICKER_PATH = "/openApi/swap/v2/quote/ticker"
DAY_MS = 86_400_000
TIMEFRAMES = ("1m", "15m", "1h", "4h", "1d")
# Как далеко назад ищется начало истории; глубже этого результат помечается «не менее».
LOOKBACK_DAYS = {"1m": 500, "15m": 300, "1h": 3000, "4h": 3000, "1d": 3000}
WARMUP_BARS = 500  # период Williams %R; прогрев в барах 15m
NON_CRYPTO = re.compile(r"^NC(CO|FX|SI|SK)")
CACHE_TTL_MS = DAY_MS
MIN_BULK_TICKERS = 20  # меньше записей в ответе без symbol: это не «все пары»


@dataclass(frozen=True, slots=True)
class Contract:
    symbol: str
    launch_ms: int
    status: int
    api_open: bool
    currency: str


def parse_contracts(data: object) -> list[Contract]:
    if not isinstance(data, list):
        raise BingXParseError(f"contracts: ожидался список, пришло {type(data).__name__}")
    contracts = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("symbol"), str):
            continue
        try:
            launch = int(item.get("launchTime") or 0)
            status = int(item.get("status", 0))
        except (TypeError, ValueError):
            continue
        api_open = str(item.get("apiStateOpen", "")).lower() == "true"
        contracts.append(
            Contract(item["symbol"], launch, status, api_open, str(item.get("currency", "")))
        )
    return contracts


def is_crypto_candidate(contract: Contract) -> tuple[bool, str]:
    """(подходит, причина отказа)."""
    if contract.status != 1 or not contract.api_open:
        return False, "не торгуется"
    if contract.currency != "USDT" or not contract.symbol.endswith("-USDT"):
        return False, "не USDT-M"
    if NON_CRYPTO.match(contract.symbol):
        return False, "контракт не на криптовалюту (по префиксу)"
    return True, ""


class Fetcher:
    """GET с лимитом частоты и повторами; ошибки биржи учитываются лимитером."""

    def __init__(
        self,
        client: BingXPublicClient,
        limiter: AdaptiveRateLimiter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.limiter = limiter
        self.sleep = sleep
        self.tally = RetryTally()
        self.requests = 0

    def get(self, path: str, params: dict[str, str | int]) -> object:
        for delay in (*RETRY_DELAYS_S, None):
            self.limiter.wait()
            self.requests += 1
            try:
                response = self.client.get(path, params)
                if response.status_code != 200:
                    raise BingXHTTPError(response.status_code, response.text[:200])
                try:
                    payload = json.loads(response.text)
                except ValueError:
                    raise BingXParseError(f"ответ не JSON: {response.text[:200]}") from None
                return unwrap_envelope(payload)
            except BingXError as exc:
                self.limiter.note_error(exc)
                if delay is None:
                    raise
                self.tally.retries += 1
                self.tally.last_retry_error = f"{type(exc).__name__}: {exc}"
                self.sleep(delay)
        raise AssertionError("недостижимо")  # pragma: no cover


def _quote_volume(item: object) -> float | None:
    if not isinstance(item, dict):
        return None
    try:
        return float(item["quoteVolume"])
    except (KeyError, TypeError, ValueError):
        return None


def fetch_turnover(
    fetcher: Fetcher, symbols: list[str], progress: Callable[[str], None] = lambda _: None
) -> tuple[dict[str, float], str]:
    """Оборот за 24 часа в USDT и способ получения («одним запросом» или «по паре»)."""
    try:
        bulk = fetcher.get(TICKER_PATH, {})
    except BingXError:
        bulk = None
    if isinstance(bulk, list) and len(bulk) >= MIN_BULK_TICKERS:
        result = {}
        for item in bulk:
            volume = _quote_volume(item)
            if isinstance(item, dict) and isinstance(item.get("symbol"), str) and volume:
                result[item["symbol"]] = volume
        return result, "одним запросом на все пары"
    result = {}
    for index, symbol in enumerate(symbols, 1):
        if index % 100 == 0:
            progress(f"  оборот: {index}/{len(symbols)}")
        try:
            data = fetcher.get(TICKER_PATH, {"symbol": symbol})
        except BingXError:
            continue
        volume = _quote_volume(data[0] if isinstance(data, list) and data else data)
        if volume:
            result[symbol] = volume
    return result, "по каждой паре отдельно"


@dataclass(frozen=True, slots=True)
class Depth:
    first_ts: int | None  # None: данных нет
    at_limit: bool = False  # свеча есть уже на границе поиска: глубже не искали

    def to_json(self) -> dict[str, Any]:
        return {"first_ts": self.first_ts, "at_limit": self.at_limit}

    @staticmethod
    def from_json(data: dict[str, Any]) -> Depth:
        return Depth(data["first_ts"], bool(data["at_limit"]))


def measure_depth(fetcher: Fetcher, symbol: str, tf: str, now_ms: int, listing_ms: int) -> Depth:
    tf_ms = tf_to_ms(tf)
    low = now_ms - LOOKBACK_DAYS[tf] * DAY_MS
    if listing_ms > 0:  # раньше листинга свечей быть не может: сужаем поиск
        low = max(low, listing_ms - DAY_MS)
    retrying = RetryingClient(fetcher.client, fetcher.sleep, fetcher.tally, fetcher.limiter)
    history = find_history_start(
        retrying, symbol, tf, low, now_ms - 2 * tf_ms, wait=fetcher.limiter.wait
    )
    fetcher.requests += history.requests
    if history.first_ts is None:
        return Depth(None)
    return Depth(history.first_ts, at_limit=history.reason == "deeper_than_low")


@dataclass(slots=True)
class PairResult:
    symbol: str
    turnover: float
    launch_ms: int
    depth: dict[str, Depth] = field(default_factory=dict)
    accepted: bool = False
    reason: str = ""


def required_depth_days(min_depth_days: float) -> float:
    return min_depth_days + WARMUP_BARS * tf_to_ms("15m") / DAY_MS


def judge(result: PairResult, now_ms: int, min_depth_days: float) -> None:
    one_minute = result.depth.get("1m")
    need = required_depth_days(min_depth_days)
    if one_minute is None or one_minute.first_ts is None:
        result.reason = "нет минутных свечей"
        return
    days = (now_ms - one_minute.first_ts) / DAY_MS
    if days < need and not one_minute.at_limit:
        result.reason = f"история 1m {days:.0f} дн. меньше нужных {need:.0f} дн."
        return
    missing = [tf for tf in TIMEFRAMES if tf != "1m" and result.depth[tf].first_ts is None]
    if missing:
        result.reason = f"нет данных по {', '.join(missing)}"
        return
    result.accepted = True


# ------------------------------------------------------------------------------- кэш


def _cache_path(data_dir: Path | str) -> Path:
    return Path(data_dir) / "reports" / "pairs_depth_cache.json"


def load_cache(data_dir: Path | str, now_ms: int) -> dict[str, dict[str, Depth]]:
    path = _cache_path(data_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cache: dict[str, dict[str, Depth]] = {}
        for symbol, entry in raw["depth"].items():
            if now_ms - int(entry["measured_ms"]) <= CACHE_TTL_MS:
                cache[symbol] = {tf: Depth.from_json(v) for tf, v in entry["tfs"].items()}
        return cache
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def save_cache(
    data_dir: Path | str, cache: dict[str, dict[str, Depth]], measured: dict[str, int]
) -> None:
    path = _cache_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "depth": {
            symbol: {
                "measured_ms": measured[symbol],
                "tfs": {tf: depth.to_json() for tf, depth in tfs.items()},
            }
            for symbol, tfs in cache.items()
        }
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- сборка


@dataclass(slots=True)
class PairsRun:
    now_ms: int
    min_depth_days: float
    top: int
    total_contracts: int = 0
    tradable: int = 0
    excluded: list[tuple[str, float, str]] = field(default_factory=list)  # (пара, оборот, причина)
    turnover_mode: str = ""
    measured: list[PairResult] = field(default_factory=list)
    requests: int = 0
    retries: int = 0

    @property
    def accepted(self) -> list[PairResult]:
        return [p for p in self.measured if p.accepted][: self.top]


def select_pairs(
    client: BingXPublicClient,
    limiter: AdaptiveRateLimiter,
    data_dir: Path | str,
    *,
    top: int = 50,
    max_candidates: int = 90,
    min_depth_days: float = 183,
    refresh: bool = False,
    now_ms: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = lambda _: None,
) -> PairsRun:
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    run = PairsRun(now, min_depth_days, top)
    fetcher = Fetcher(client, limiter, sleep)
    contracts = parse_contracts(fetcher.get(CONTRACTS_PATH, {}))
    run.total_contracts = len(contracts)
    candidates: dict[str, Contract] = {}
    rejected: dict[str, tuple[Contract, str]] = {}
    for contract in contracts:
        ok, why = is_crypto_candidate(contract)
        if ok:
            candidates[contract.symbol] = contract
        elif contract.status == 1 and contract.api_open and contract.currency == "USDT":
            rejected[contract.symbol] = (contract, why)
    run.tradable = len(candidates) + len(rejected)
    progress(
        f"Контрактов {len(contracts)}; торгуется в USDT {run.tradable}; "
        f"кандидатов после исключений {len(candidates)}"
    )

    turnover, run.turnover_mode = fetch_turnover(
        fetcher, sorted({*candidates, *rejected}), progress
    )
    progress(f"Оборот получен ({run.turnover_mode}): {len(turnover)} пар")
    run.excluded = sorted(
        ((symbol, turnover.get(symbol, 0.0), why) for symbol, (_, why) in rejected.items()),
        key=lambda item: -item[1],
    )
    ranked = sorted((s for s in candidates if s in turnover), key=lambda s: -turnover[s])[
        :max_candidates
    ]

    cache = {} if refresh else load_cache(data_dir, now)
    measured_at = {symbol: now for symbol in cache}
    for index, symbol in enumerate(ranked, 1):
        if len(run.accepted) >= top:
            break
        contract = candidates[symbol]
        result = PairResult(symbol, turnover[symbol], contract.launch_ms)
        if symbol in cache:
            result.depth = cache[symbol]
            progress(f"[{index}/{len(ranked)}] {symbol}: глубина из кэша")
        else:
            for tf in TIMEFRAMES:
                result.depth[tf] = measure_depth(fetcher, symbol, tf, now, contract.launch_ms)
                if tf == "1m":
                    one = result.depth["1m"]
                    days = 0 if one.first_ts is None else (now - one.first_ts) / DAY_MS
                    if one.first_ts is None or (
                        days < required_depth_days(min_depth_days) and not one.at_limit
                    ):
                        # дальше мерить незачем: пара не пройдёт по минутной истории
                        for rest in TIMEFRAMES[1:]:
                            result.depth[rest] = Depth(None)
                        break
            cache[symbol] = result.depth
            measured_at[symbol] = now
            save_cache(data_dir, cache, measured_at)
            progress(
                f"[{index}/{len(ranked)}] {symbol}: оборот {result.turnover / 1e6:,.1f} млн, "
                f"запросов {fetcher.requests}, скорость {limiter.rate:g}/с"
            )
        judge(result, now, min_depth_days)
        run.measured.append(result)
    run.requests = fetcher.requests
    run.retries = fetcher.tally.retries
    return run


# ------------------------------------------------------------------------------ отчёт


def _date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d")


def _depth_cell(depth: Depth | None, now_ms: int) -> str:
    if depth is None or depth.first_ts is None:
        return "нет"
    days = (now_ms - depth.first_ts) / DAY_MS
    prefix = "не менее " if depth.at_limit else ""
    return f"{prefix}{days:.0f} дн. (с {_date(depth.first_ts)})"


def render_proposal(run: PairsRun) -> str:
    now = run.now_ms
    accepted = run.accepted
    lines = [
        "# Предложение пар для пула (P01-T06)",
        "",
        f"Сформировано {format_ts(now)}. Решение по списку принимает пользователь (D-06); "
        "`config/symbols.yaml` не менялся, история не загружалась.",
        "",
        "## Как построено",
        "",
        f"- Контрактов в ответе биржи: {run.total_contracts}; торгуется в USDT: {run.tradable}; "
        f"оборот получен {run.turnover_mode}.",
        "- Кандидаты ранжированы по обороту за 24 часа (`quoteVolume`, снимок на момент запуска).",
        f"- Глубина истории измерена поиском самой ранней свечи для 1m, нативного 15m, 1h, 4h, 1d. "
        f"Нужная глубина 1m: {run.min_depth_days:g} дн. плюс прогрев "
        f"{WARMUP_BARS} баров 15m, всего {required_depth_days(run.min_depth_days):.0f} дн.",
        f"- Запросов к бирже: {run.requests}, повторов после ошибок: {run.retries}.",
        "",
        "## Предложение",
        "",
        f"Принято пар: {len(accepted)} из запрошенных {run.top}.",
        "",
        "| № | Пара | Оборот 24 ч, млн USDT | Листинг | 1m | 15m (нативный) | 1h | 4h | 1d |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for number, pair in enumerate(accepted, 1):
        age = (now - pair.launch_ms) / DAY_MS if pair.launch_ms else None
        listing = "нет даты" if age is None else f"{_date(pair.launch_ms)} ({age:.0f} дн.)"
        cells = " | ".join(_depth_cell(pair.depth.get(tf), now) for tf in TIMEFRAMES)
        lines.append(
            f"| {number} | {pair.symbol} | {pair.turnover / 1e6:,.1f} | {listing} | {cells} |"
        )
    rejected = [p for p in run.measured if not p.accepted]
    if rejected:
        lines += [
            "",
            "## Из верхней части по обороту, но не вошли",
            "",
            "| Пара | Оборот 24 ч, млн USDT | Причина |",
            "| --- | --- | --- |",
        ]
        lines += [f"| {p.symbol} | {p.turnover / 1e6:,.1f} | {p.reason} |" for p in rejected]
    if run.excluded:
        lines += [
            "",
            "## Исключены до измерения (самые оборотистые)",
            "",
            "| Пара | Оборот 24 ч, млн USDT | Причина |",
            "| --- | --- | --- |",
        ]
        lines += [
            f"| {symbol} | {volume / 1e6:,.1f} | {why} |"
            for symbol, volume, why in run.excluded[:30]
        ]
        lines.append("")
        lines.append(
            "Префиксы NCCO, NCFX, NCSI, NCSK приняты как признак контрактов не на криптовалюту; "
            "список не подтверждён документацией, любую пару можно вернуть."
        )
    lines += [
        "",
        "## Ограничения",
        "",
        "- **Survivorship bias.** Список построен по контрактам, существующим сегодня. "
        "Делистингованные пары в него не входят, поэтому в истории нет проигравших: результаты "
        "на этом пуле оптимистичнее реальных. Масштаб смещения не оценивался.",
        "- Оборот за 24 часа это один день: состав верхушки списка от запуска к запуску "
        "меняется, особенно ближе к 50-му месту.",
        "- Нативный 15m у BingX хранится около 100 суток, 1m около 366; более ранний 15m "
        "собирается ресемплом из 1m (поправка B).",
    ]
    return "\n".join(lines) + "\n"


def write_proposal(data_dir: Path | str, run: PairsRun) -> Path:
    path = Path(data_dir) / "reports" / "pairs_proposal.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_proposal(run), encoding="utf-8")
    return path
