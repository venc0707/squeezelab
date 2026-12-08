"""Рекордер (P01-T05): непрерывная запись минутных корзин сделок, OI и funding.

Что делает `Recorder.run`:

- по каждой паре держит WebSocket `{пара}@trade` (gzip, ответ `Pong` на `Ping`), копит сделки в
  минутные корзины (`recorder_core.TradeAggregator`), финализирует их с выдержкой;
- раз в `oi_interval_s` и `funding_interval_s` опрашивает REST: открытый интерес (с пересчётом по
  mark price: сырое значение, расчётная пара, цена и её вид) и premiumIndex (mark, index, funding);
- следит за целостностью: переподключается с нарастающей паузой, «немой» поток (нет сообщений
  `ws_silence_timeout_s`) считает обрывом, каждый разрыв описывает событием gap
  (`start`, `stop`, `ws_disconnect`, `rest_error`, `clock`) в `recorder_events.jsonl`;
- раз в час сверяет часы с биржей: расхождение больше порога помечает минуты неполными;
- сбрасывает накопленное сегментами раз в `flush_interval_s`, раз в сутки сливает сегменты;
- шлёт тревоги в Telegram (best-effort, по каждому виду не чаще раза в 30 минут): длинный разрыв,
  диск заполнен; сбой Telegram запись не останавливает;
- по сигналу остановки корректно сбрасывает всё, пишет событие stop и чистое состояние.

Все времена внутри в миллисекундах; часы (`clock`) и интервалы (`RecorderTiming`) подменяются в
тестах.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from websockets.asyncio.client import connect

from squeezelab.app.settings import RecorderConfig, TelegramSecrets
from squeezelab.data.bingx_rest import BingXError, BingXPublicClient
from squeezelab.data.recorder_core import (
    MINUTE_MS,
    CoverageTracker,
    PremiumSample,
    RestTracker,
    TradeAggregator,
    TradeParseError,
    derive_oi,
    fetch_last_price,
    fetch_open_interest,
    fetch_premium,
    fetch_server_time,
    parse_trade_message,
)
from squeezelab.data.recorder_probe import DEFAULT_WS_URL, decode_message
from squeezelab.data.recorder_store import (
    STREAMS,
    EventLog,
    RecorderState,
    SegmentStore,
    load_state,
    save_state,
)
from squeezelab.notify.telegram import TelegramClient, TelegramError

log = logging.getLogger("squeezelab.recorder")

SUBSCRIBE_ID = "squeezelab-recorder"
ALERT_MIN_INTERVAL_S = 1800.0
STATS_EVENT_EVERY_S = 3600.0


@dataclass
class RecorderTiming:
    """Интервалы работы в секундах (в тестах уменьшаются)."""

    tick_s: float = 1.0  # как часто финализируются корзины
    heartbeat_s: float = 30.0
    flush_s: float = 300.0
    oi_s: float = 60.0
    funding_s: float = 60.0
    clock_s: float = 3600.0
    disk_s: float = 300.0
    silence_s: float = 30.0
    backoff_start_s: float = 1.0
    backoff_max_s: float = 60.0
    ack_timeout_s: float = 10.0
    restart_s: float = 5.0  # пауза перед перезапуском упавшей внутренней задачи
    finalize_delay_s: float = 5.0

    @classmethod
    def from_config(cls, cfg: RecorderConfig) -> RecorderTiming:
        return cls(
            flush_s=float(cfg.flush_interval_s),
            oi_s=float(cfg.oi_interval_s),
            funding_s=float(cfg.funding_interval_s),
            clock_s=float(cfg.clock_check_interval_s),
            silence_s=float(cfg.ws_silence_timeout_s),
            finalize_delay_s=cfg.trade_finalize_delay_s,
        )


class Alerts:
    """Тревоги в Telegram: не чаще раза в `min_interval_s` по каждому виду, сбои не страшны."""

    def __init__(
        self,
        send: Callable[[str], None] | None,
        clock: Callable[[], float] = time.time,
        min_interval_s: float = ALERT_MIN_INTERVAL_S,
    ) -> None:
        self._send = send
        self._clock = clock
        self._min_interval = min_interval_s
        self._last: dict[str, float] = {}

    def notify(self, kind: str, text: str) -> bool:
        """Отправляет тревогу. Возвращает True, если попытка отправки была сделана."""
        if self._send is None:
            return False
        now = self._clock()
        last = self._last.get(kind)
        if last is not None and now - last < self._min_interval:
            return False
        self._last[kind] = now
        try:
            self._send(text)
        except Exception as exc:
            log.warning("тревога %s не отправлена: %s", kind, exc)
        return True


@dataclass
class SymbolState:
    symbol: str
    aggregator: TradeAggregator
    coverage: CoverageTracker = field(default_factory=CoverageTracker)
    ws_up: bool = False
    last_alive_ms: int = 0
    pending: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {stream: [] for stream in STREAMS}
    )
    premium: tuple[int, PremiumSample] | None = None
    reported_gaps: int = 0  # сколько id-разрывов уже описано событиями
    reported_missing: int = 0


class Recorder:
    def __init__(
        self,
        cfg: RecorderConfig,
        data_dir: Path | str,
        *,
        rest: BingXPublicClient,
        timing: RecorderTiming | None = None,
        ws_url: str = DEFAULT_WS_URL,
        clock: Callable[[], float] = time.time,
        alerts: Alerts | None = None,
        connect_fn: Callable[..., Any] = connect,
        version: str = "",
    ) -> None:
        self.cfg = cfg
        self.data_dir = Path(data_dir)
        self.rest = rest
        self.timing = timing or RecorderTiming.from_config(cfg)
        self.ws_url = ws_url
        self._clock = clock
        self._alerts = alerts or Alerts(None)
        self._connect = connect_fn
        self._version = version
        self.events = EventLog(self.data_dir)
        self.stores = {stream: SegmentStore(self.data_dir, stream) for stream in STREAMS}
        self.symbols: dict[str, SymbolState] = {}
        self._flush_lock = asyncio.Lock()
        self._clock_ok = True
        self._clock_bad_since: int | None = None
        self._offset_ms = 0  # часы машины минус часы биржи
        self._started_ms = 0
        self._last_compact_day: str | None = None
        self._parse_errors = 0

    # ---------------------------------------------------------------- вспомогательное

    def _now_ms(self) -> int:
        return int(self._clock() * 1000)

    async def _sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)

    def _event(self, event: dict[str, Any]) -> None:
        event.setdefault("ts_ms", self._now_ms())
        try:
            self.events.append(event)
        except OSError as exc:
            log.error("событие не записано (%s): %s", exc, event)

    async def _alert(self, kind: str, text: str) -> None:
        await asyncio.to_thread(self._alerts.notify, kind, text)

    async def _record_gap(
        self, stream: str, symbol: str | None, start_ms: int, end_ms: int, reason: str, detail: str
    ) -> None:
        duration_s = max(0, end_ms - start_ms) / 1000
        self._event(
            {
                "type": "gap",
                "stream": stream,
                "symbol": symbol,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_s": round(duration_s, 3),
                "reason": reason,
                "detail": detail,
                "ts_ms": end_ms,
            }
        )
        log.warning(
            "разрыв %s %s: %.1f с, причина %s: %s", stream, symbol, duration_s, reason, detail
        )
        if duration_s >= self.cfg.gap_alert_after_s:
            await self._alert(
                f"gap:{stream}:{symbol}",
                f"SqueezeLab recorder: разрыв {stream} {symbol or ''} {duration_s / 60:.1f} мин, "
                f"причина {reason}: {detail}",
            )

    # ---------------------------------------------------------------------- запуск

    async def run(self, stop: asyncio.Event) -> None:
        self._started_ms = self._now_ms()
        first_minute = self._started_ms - self._started_ms % MINUTE_MS
        for symbol in self.cfg.symbols:
            self.symbols[symbol] = SymbolState(
                symbol,
                TradeAggregator(
                    first_minute, finalize_delay_ms=int(self.timing.finalize_delay_s * 1000)
                ),
            )
        await self._startup()
        tasks = [
            asyncio.create_task(self._supervise("finalize", self._finalize_loop), name="finalize"),
            asyncio.create_task(self._supervise("flush", self._flush_loop), name="flush"),
            asyncio.create_task(
                self._supervise("heartbeat", self._heartbeat_loop), name="heartbeat"
            ),
            asyncio.create_task(self._supervise("clock", self._clock_loop), name="clock"),
            asyncio.create_task(self._supervise("disk", self._disk_loop), name="disk"),
        ]
        for st in self.symbols.values():
            for name, loop in (
                ("trades", self._trades_loop),
                ("oi", self._oi_loop),
                ("funding", self._funding_loop),
            ):
                tasks.append(asyncio.create_task(self._supervise(name, partial(loop, st))))
        try:
            await stop.wait()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._shutdown()

    async def _startup(self) -> None:
        now = self._now_ms()
        state = load_state(self.data_dir)
        if state is not None:
            clean = state.stopped_cleanly
            start = state.stopped_at_ms if clean and state.stopped_at_ms else state.last_alive_ms
            if now > start:
                await self._record_gap(
                    "recorder",
                    None,
                    start,
                    now,
                    "stop" if clean else "start",
                    "предыдущий запуск остановлен штатно"
                    if clean
                    else "предыдущий запуск не завершился корректно (падение, питание)",
                )
        self._event(
            {
                "type": "start",
                "ts_ms": now,
                "symbols": list(self.symbols),
                "version": self._version,
                "oi_value_unit": self.cfg.oi_value_unit,
            }
        )
        await asyncio.to_thread(save_state, self.data_dir, RecorderState(now, False, None))
        await asyncio.to_thread(self._compact_all)

    async def _shutdown(self) -> None:
        now = self._now_ms()
        off = self._offset_ms if self._clock_ok else 0
        for st in self.symbols.values():
            st.coverage.disconnect(now)
            # Допускаем корзины до конца текущей минуты: последняя неполная получит complete=false.
            bars = st.aggregator.pop_ready(
                now - off + 2 * MINUTE_MS + int(self.timing.finalize_delay_s * 1000),
                self._covers(st, off, now),
            )
            st.pending["trades_1m"].extend(b.as_row() for b in bars)
        await self._flush()
        self._event({"type": "stop", "ts_ms": now})
        await asyncio.to_thread(save_state, self.data_dir, RecorderState(now, True, now))

    async def _supervise(self, name: str, factory: Callable[[], Any]) -> None:
        """Перезапускает внутреннюю задачу после неожиданной ошибки: рекордер не должен умирать."""
        while True:
            try:
                await factory()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("задача %s упала", name)
                self._event(
                    {"type": "error", "where": name, "detail": f"{type(exc).__name__}: {exc}"}
                )
                await self._sleep(self.timing.restart_s)

    # --------------------------------------------------------------- поток сделок

    def _set_ws_state(self, st: SymbolState, up: bool, ts_ms: int) -> None:
        st.ws_up = up
        if up and self._clock_ok:
            st.coverage.connect(ts_ms)
        elif not up:
            st.coverage.disconnect(ts_ms)

    async def _trades_loop(self, st: SymbolState) -> None:
        t = self.timing
        backoff = t.backoff_start_s
        gap_start: int | None = None
        gap_detail = ""
        while True:
            try:
                async with self._connect(
                    self.ws_url,
                    proxy=None,
                    open_timeout=10,
                    ping_interval=None,
                    max_size=2**22,
                ) as ws:
                    await ws.send(
                        json.dumps(
                            {
                                "id": SUBSCRIBE_ID,
                                "reqType": "sub",
                                "dataType": f"{st.symbol}@trade",
                            }
                        )
                    )
                    await asyncio.wait_for(self._wait_ack(ws, st), timeout=t.ack_timeout_s)
                    now = self._now_ms()
                    st.last_alive_ms = now
                    self._set_ws_state(st, True, now)
                    if gap_start is not None:
                        await self._record_gap(
                            "trades", st.symbol, gap_start, now, "ws_disconnect", gap_detail
                        )
                        gap_start = None
                    backoff = t.backoff_start_s
                    await self._read_trades(ws, st)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                if st.ws_up:
                    self._set_ws_state(st, False, st.last_alive_ms)
                if gap_start is None:
                    gap_start = st.last_alive_ms or self._started_ms
                gap_detail = detail
                log.warning("WebSocket %s: %s", st.symbol, detail)
            await self._sleep(backoff)
            backoff = min(backoff * 2, t.backoff_max_s)

    async def _wait_ack(self, ws: Any, st: SymbolState) -> None:
        while True:
            raw = await ws.recv()
            text = decode_message(raw)
            if text.strip().lower() == "ping":
                await ws.send("Pong")
                continue
            try:
                payload = json.loads(text)
            except ValueError:
                continue
            if isinstance(payload, dict) and payload.get("id") == SUBSCRIBE_ID:
                if payload.get("code") != 0:
                    raise RuntimeError(f"подписка отклонена: {text[:200]}")
                return
            self._handle_text(st, text, self._now_ms())  # сделки могли прийти раньше ответа

    async def _read_trades(self, ws: Any, st: SymbolState) -> None:
        silence_ms = int(self.timing.silence_s * 1000)
        poll = min(self.timing.silence_s, 1.0)
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=poll)
            except TimeoutError:
                if self._now_ms() - st.last_alive_ms > silence_ms:
                    raise TimeoutError(
                        f"тишина в потоке дольше {self.timing.silence_s:g} с"
                    ) from None
                continue
            now = self._now_ms()
            st.last_alive_ms = now
            text = decode_message(raw)
            if text.strip().lower() == "ping":
                await ws.send("Pong")
                continue
            self._handle_text(st, text, now)

    def _handle_text(self, st: SymbolState, text: str, recv_ms: int) -> None:
        try:
            trades = parse_trade_message(text, st.symbol)
        except TradeParseError as exc:
            self._parse_errors += 1
            if self._parse_errors <= 20:
                self._event({"type": "parse_error", "symbol": st.symbol, "detail": str(exc)[:300]})
            return
        if not trades:
            return
        for trade in trades:
            st.aggregator.add(trade, recv_ms)
        stats = st.aggregator.stats
        if stats.id_gaps > st.reported_gaps:
            self._event(
                {
                    "type": "trade_id_gap",
                    "symbol": st.symbol,
                    "gaps": stats.id_gaps - st.reported_gaps,
                    "missing_ids": stats.missing_ids - st.reported_missing,
                }
            )
            st.reported_gaps, st.reported_missing = stats.id_gaps, stats.missing_ids

    # ------------------------------------------------------------------ опрос REST

    async def _funding_loop(self, st: SymbolState) -> None:
        tracker = RestTracker("funding", st.symbol)
        while True:
            now = self._now_ms()
            try:
                sample = await asyncio.to_thread(fetch_premium, self.rest, st.symbol)
            except BingXError as exc:
                tracker.fail(now, f"{type(exc).__name__}: {exc}")
            else:
                st.premium = (now, sample)
                st.pending["funding"].append(
                    {
                        "ts_local": now,
                        "ts_update": sample.ts_update,
                        "mark_price": sample.mark_price,
                        "index_price": sample.index_price,
                        "last_funding_rate": sample.last_funding_rate,
                        "next_funding_time": sample.next_funding_time,
                        "funding_interval_h": sample.funding_interval_h,
                    }
                )
                gap = tracker.ok(now)
                if gap:
                    await self._record_gap(
                        "funding", st.symbol, gap[0], gap[1], "rest_error", gap[2]
                    )
            await self._sleep(self.timing.funding_s)

    async def _oi_loop(self, st: SymbolState) -> None:
        tracker = RestTracker("oi", st.symbol)
        while True:
            now = self._now_ms()
            try:
                oi = await asyncio.to_thread(fetch_open_interest, self.rest, st.symbol)
                price: float | None = None
                kind = "none"
                fresh_ms = int(self.timing.oi_s * 2000) + 1000
                if st.premium is not None and now - st.premium[0] <= fresh_ms:
                    price, kind = st.premium[1].mark_price, "mark"
                else:
                    try:
                        price = await asyncio.to_thread(fetch_last_price, self.rest, st.symbol)
                        kind = "last"
                    except BingXError:
                        price, kind = None, "none"
                derived = derive_oi(oi.raw, price, self.cfg.oi_value_unit)
                st.pending["oi"].append(
                    {
                        "ts_local": now,
                        "ts_exchange": oi.ts_exchange,
                        "oi_raw": oi.raw,
                        "oi_unit": self.cfg.oi_value_unit,
                        "oi_qty": derived.qty,
                        "oi_notional": derived.notional,
                        "oi_qty_derived": derived.qty_derived,
                        "oi_notional_derived": derived.notional_derived,
                        "price": price,
                        "price_kind": kind,
                    }
                )
            except BingXError as exc:
                tracker.fail(now, f"{type(exc).__name__}: {exc}")
            else:
                gap = tracker.ok(now)
                if gap:
                    await self._record_gap("oi", st.symbol, gap[0], gap[1], "rest_error", gap[2])
            await self._sleep(self.timing.oi_s)

    # --------------------------------------------------------------- общие циклы

    def _offset(self) -> int:
        return self._offset_ms if self._clock_ok else 0

    @staticmethod
    def _covers(st: SymbolState, off: int, now: int) -> Callable[[int, int], bool]:
        """Функция «был ли рекордер подключён всю минуту» в часах биржи (с учётом смещения)."""

        def covers(start_ms: int, end_ms: int) -> bool:
            return st.coverage.covers(start_ms + off, end_ms + off, now)

        return covers

    async def _finalize_loop(self) -> None:
        while True:
            now = self._now_ms()
            off = self._offset()
            for st in self.symbols.values():
                bars = st.aggregator.pop_ready(now - off, self._covers(st, off, now))
                if bars:
                    st.pending["trades_1m"].extend(b.as_row() for b in bars)
                st.coverage.prune(now - 2 * 3_600_000)
            await self._sleep(self.timing.tick_s)

    def _write_snapshots(
        self, snapshots: list[tuple[str, str, list[dict[str, Any]]]]
    ) -> list[tuple[str, str, list[dict[str, Any]]]]:
        failed = []
        for symbol, stream, rows in snapshots:
            try:
                self.stores[stream].append(symbol, rows)
            except Exception as exc:
                log.error("запись %s %s не удалась: %s", stream, symbol, exc)
                failed.append((symbol, stream, rows))
        return failed

    async def _flush(self) -> None:
        async with self._flush_lock:
            snapshots: list[tuple[str, str, list[dict[str, Any]]]] = []
            for st in self.symbols.values():
                for stream, rows in st.pending.items():
                    if rows:
                        snapshots.append((st.symbol, stream, list(rows)))
                        rows.clear()
            if snapshots:
                failed = await asyncio.to_thread(self._write_snapshots, snapshots)
                for symbol, stream, rows in failed:
                    self.symbols[symbol].pending[stream][:0] = rows
                    self._event(
                        {
                            "type": "error",
                            "where": "flush",
                            "detail": f"{stream} {symbol}: {len(rows)} строк",
                        }
                    )
            today = datetime.fromtimestamp(self._now_ms() / 1000, tz=UTC).date().isoformat()
            if today != self._last_compact_day:
                await asyncio.to_thread(self._compact_all)

    def _compact_all(self) -> None:
        today = datetime.fromtimestamp(self._now_ms() / 1000, tz=UTC).date()
        for store in self.stores.values():
            for symbol in self.symbols:
                try:
                    store.compact_before(symbol, today)
                except Exception as exc:
                    log.error("слияние сегментов %s %s не удалось: %s", store.stream, symbol, exc)
        self._last_compact_day = today.isoformat()

    async def _flush_loop(self) -> None:
        while True:
            await self._sleep(self.timing.flush_s)
            await asyncio.shield(self._flush())

    async def _heartbeat_loop(self) -> None:
        last_stats = self._now_ms()
        while True:
            now = self._now_ms()
            try:
                await asyncio.to_thread(save_state, self.data_dir, RecorderState(now, False, None))
            except OSError as exc:
                log.error("сердцебиение не записано: %s", exc)
            if now - last_stats >= STATS_EVENT_EVERY_S * 1000:
                last_stats = now
                for st in self.symbols.values():
                    s = st.aggregator.stats
                    self._event(
                        {
                            "type": "trade_stats",
                            "symbol": st.symbol,
                            "trades": s.trades,
                            "duplicates": s.duplicates,
                            "late": s.late,
                            "id_gaps": s.id_gaps,
                            "missing_ids": s.missing_ids,
                        }
                    )
            await self._sleep(self.timing.heartbeat_s)

    async def _clock_loop(self) -> None:
        while True:
            t0 = self._now_ms()
            try:
                server = await asyncio.to_thread(fetch_server_time, self.rest)
            except BingXError as exc:
                log.warning("время биржи не получено: %s", exc)
            else:
                t1 = self._now_ms()
                await self._apply_clock((t0 + t1) // 2 - server, t1)
            await self._sleep(self.timing.clock_s)

    async def _apply_clock(self, offset_ms: int, now: int) -> None:
        self._offset_ms = offset_ms
        bad = abs(offset_ms) > self.cfg.clock_max_offset_ms
        if bad and self._clock_ok:
            self._clock_ok = False
            self._clock_bad_since = now
            for st in self.symbols.values():
                st.coverage.disconnect(now)
            self._event({"type": "clock", "state": "bad", "offset_ms": offset_ms, "ts_ms": now})
            await self._alert(
                "clock",
                f"SqueezeLab recorder: часы машины расходятся с биржей на {offset_ms} мс; "
                "минуты помечаются неполными",
            )
        elif not bad and not self._clock_ok:
            since = self._clock_bad_since if self._clock_bad_since is not None else now
            self._clock_ok = True
            self._clock_bad_since = None
            for st in self.symbols.values():
                if st.ws_up:
                    st.coverage.connect(now)
                await self._record_gap(
                    "trades",
                    st.symbol,
                    since,
                    now,
                    "clock",
                    f"расхождение часов, сейчас {offset_ms} мс",
                )
            self._event({"type": "clock", "state": "ok", "offset_ms": offset_ms, "ts_ms": now})

    async def _disk_loop(self) -> None:
        while True:
            probe = self.data_dir
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            try:
                usage = shutil.disk_usage(probe)
            except OSError as exc:
                log.warning("диск не проверен: %s", exc)
            else:
                percent = usage.used / usage.total * 100 if usage.total else 0.0
                if percent > self.cfg.disk_alert_percent:
                    self._event({"type": "disk", "percent": round(percent, 1)})
                    await self._alert(
                        "disk",
                        f"SqueezeLab recorder: диск данных заполнен на {percent:.0f} % "
                        f"(порог {self.cfg.disk_alert_percent} %)",
                    )
            await self._sleep(self.timing.disk_s)


def build_alert_sender(secrets: TelegramSecrets) -> Callable[[str], None] | None:
    """Отправитель тревог в Telegram или `None`, если Telegram не настроен."""
    token = secrets.telegram_bot_token
    if token is None or not secrets.telegram_chat_ids:
        return None
    chat_ids = list(secrets.telegram_chat_ids)
    proxy = secrets.telegram_proxy_url

    def send(text: str) -> None:
        # Короткий тайм-аут: тревога не должна задерживать запись (она идёт в отдельном потоке).
        with TelegramClient(token, chat_ids, proxy=proxy, timeout=5.0) as client:
            for chat_id in chat_ids:
                try:
                    client.send_message(chat_id, text)
                except TelegramError as exc:
                    log.warning("Telegram: тревога в чат %s не отправлена: %s", chat_id, exc)

    return send
