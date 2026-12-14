"""Рекордер (P01-T05): непрерывная запись минутных корзин сделок, OI и funding.

Что делает `Recorder.run`:

- по каждой паре держит `ws_connections` параллельных WebSocket `{пара}@trade` (gzip, ответ
  `Pong` на `Ping`), отсеивает повторы по id сделки (разрыв потока только когда замолчали все),
  копит сделки в минутные корзины (`recorder_core.TradeAggregator`), финализирует их с выдержкой;
- раз в `oi_interval_s` и `funding_interval_s` опрашивает REST: открытый интерес (с пересчётом по
  mark price: сырое значение, расчётная пара, цена и её вид) и premiumIndex (mark, index, funding);
- следит за целостностью: переподключается с нарастающей паузой, «немой» поток (нет сообщений
  `ws_silence_timeout_s`) и умершую подписку (нет сделок `ws_no_trades_timeout_s`) считает
  обрывом; минуту закрывает только после сделки из следующей минуты (иначе зависшее соединение
  дало бы `complete=true`); каждый разрыв описывает событием gap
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
    InstanceLock,
    RecorderState,
    SegmentStore,
    load_state,
    save_state,
)
from squeezelab.notify.telegram import TelegramClient, TelegramError

log = logging.getLogger("squeezelab.recorder")

CLOCK_MAX_RTT_MS = 1000  # при более долгом ответе середина запроса ничего не говорит о часах
CLOCK_SAMPLES = 3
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
    no_trades_s: float = 120.0
    backoff_start_s: float = 1.0
    backoff_max_s: float = 60.0
    ack_timeout_s: float = 10.0
    restart_s: float = 5.0  # пауза перед перезапуском упавшей внутренней задачи
    finalize_delay_s: float = 5.0
    clock_retry_s: float = 60.0  # повтор сверки, если часы «плохие» или сверить не удалось
    stagger_s: float = 7.0  # сдвиг старта соседних соединений, чтобы не замирали разом

    @classmethod
    def from_config(cls, cfg: RecorderConfig) -> RecorderTiming:
        return cls(
            flush_s=float(cfg.flush_interval_s),
            oi_s=float(cfg.oi_interval_s),
            funding_s=float(cfg.funding_interval_s),
            clock_s=float(cfg.clock_check_interval_s),
            silence_s=float(cfg.ws_silence_timeout_s),
            no_trades_s=float(cfg.ws_no_trades_timeout_s),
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
class Link:
    """Одно из параллельных соединений пары."""

    index: int
    up: bool = False
    up_since_ms: int = 0
    last_alive_ms: int = 0  # последнее любое сообщение, включая Ping
    proven_ms: int = 0  # ответ на подписку или сделка
    remote: str = ""  # адрес сервера биржи, для разбора обрывов


@dataclass
class SymbolState:
    symbol: str
    aggregator: TradeAggregator
    coverage: CoverageTracker = field(default_factory=CoverageTracker)
    links: list[Link] = field(default_factory=list)
    proven_ms: int = 0  # последнее доказательство живого потока: новая сделка или восстановление
    ws_gap: tuple[int, str] | None = None  # незакрытый разрыв потока: начало и причина
    rest: dict[str, RestTracker] = field(default_factory=dict)
    pending: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {stream: [] for stream in STREAMS}
    )
    premium: tuple[int, PremiumSample] | None = None
    reported_gaps: int = 0  # сколько id-разрывов уже описано событиями
    reported_missing: int = 0

    @property
    def ws_up(self) -> bool:
        return any(link.up for link in self.links)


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
        self._flushed_ms = 0
        self._alert_tasks: set[asyncio.Task[bool]] = set()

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

    def _alert(self, kind: str, text: str) -> None:
        """Отправляет тревогу в фоне: медленный Telegram не должен задерживать чтение потока."""
        task = asyncio.create_task(asyncio.to_thread(self._alerts.notify, kind, text))
        self._alert_tasks.add(task)
        task.add_done_callback(self._alert_tasks.discard)

    def _record_gap(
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
            self._alert(
                f"gap-end:{stream}:{symbol}",
                f"SqueezeLab recorder: разрыв {stream} {symbol or ''} {duration_s / 60:.1f} мин, "
                f"причина {reason}: {detail}",
            )

    # ---------------------------------------------------------------------- запуск

    async def run(self, stop: asyncio.Event) -> None:
        """Пишет до события `stop`. RecorderBusyError, если каталог занят другим рекордером."""
        with InstanceLock(self.data_dir):
            await self._run(stop)

    async def _run(self, stop: asyncio.Event) -> None:
        self._started_ms = self._flushed_ms = self._now_ms()
        # Часы сверяются до первой корзины: при сильно спешащих часах все сделки иначе
        # оказались бы «опоздавшими» и пропали.
        await self._check_clock()
        exchange_now = self._now_ms() - self._offset_ms
        first_minute = exchange_now - exchange_now % MINUTE_MS
        for symbol in self.cfg.symbols:
            self.symbols[symbol] = SymbolState(
                symbol,
                TradeAggregator(
                    first_minute, finalize_delay_ms=int(self.timing.finalize_delay_s * 1000)
                ),
                links=[Link(i) for i in range(self.cfg.ws_connections)],
                rest={name: RestTracker(name, symbol) for name in ("oi", "funding")},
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
            for link in st.links:
                run_link = partial(self._trades_loop, st, link)
                tasks.append(asyncio.create_task(self._supervise("trades", run_link)))
            for name, loop in (("oi", self._oi_loop), ("funding", self._funding_loop)):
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
            self._record_downtime(state, now)
        self._event(
            {
                "type": "start",
                "ts_ms": now,
                "symbols": list(self.symbols),
                "version": self._version,
                "oi_value_unit": self.cfg.oi_value_unit,
            }
        )
        await self._save_heartbeat()
        await asyncio.to_thread(self._compact_all)

    def _record_downtime(self, state: RecorderState, now: int) -> None:
        """Описывает разрыв между прошлым запуском и этим."""
        if state.stopped_cleanly and state.stopped_at_ms:
            start, reason = state.stopped_at_ms, "stop"
            detail = "предыдущий запуск остановлен штатно"
        else:
            start, reason = state.last_alive_ms, "start"
            detail = "предыдущий запуск не завершился корректно (падение, питание)"
            if state.flushed_ms is not None:
                # То, что не успело попасть на диск, потеряно: разрыв начинается раньше
                # последнего сердцебиения, с первой не гарантированно записанной минуты.
                lag = int((self.timing.finalize_delay_s + self.timing.tick_s) * 1000)
                safe = state.flushed_ms - lag
                start = min(start, safe - safe % MINUTE_MS)
        if now > start:
            self._record_gap("recorder", None, start, now, reason, detail)
        for gap in state.open_gaps:  # обрывы, начавшиеся до падения
            try:
                begin = int(gap["start_ms"])
                if begin < start:
                    self._record_gap(
                        str(gap["stream"]),
                        gap.get("symbol"),
                        begin,
                        start,
                        str(gap["reason"]),
                        str(gap.get("detail", "")),
                    )
            except (KeyError, TypeError, ValueError):
                log.warning("незакрытый разрыв в состоянии не разобран: %r", gap)

    def _open_gaps(self) -> list[dict[str, Any]]:
        """Разрывы, которые идут прямо сейчас (ещё не восстановились)."""
        gaps: list[dict[str, Any]] = []

        def add(stream: str, symbol: str, start_ms: int, reason: str, detail: str) -> None:
            gaps.append(
                {
                    "stream": stream,
                    "symbol": symbol,
                    "start_ms": start_ms,
                    "reason": reason,
                    "detail": detail,
                }
            )

        for st in self.symbols.values():
            if st.ws_gap is not None:
                add("trades", st.symbol, st.ws_gap[0], "ws_disconnect", st.ws_gap[1])
            if self._clock_bad_since is not None:
                add("trades", st.symbol, self._clock_bad_since, "clock", "расхождение часов")
            for name, tracker in st.rest.items():
                if tracker.first_fail_ms is not None:
                    begin = tracker.last_ok_ms or tracker.first_fail_ms
                    add(name, st.symbol, begin, "rest_error", tracker.last_error)
        return gaps

    async def _save_heartbeat(self, stopped_at: int | None = None) -> None:
        state = RecorderState(
            self._now_ms(),
            stopped_at is not None,
            stopped_at,
            self._flushed_ms,
            () if stopped_at is not None else tuple(self._open_gaps()),
        )
        try:
            await asyncio.to_thread(save_state, self.data_dir, state)
        except OSError as exc:
            log.error("сердцебиение не записано: %s", exc)

    async def _shutdown(self) -> None:
        now = self._now_ms()
        for st in self.symbols.values():
            # Давно без сделок: дальше последней покрытие не подтверждено.
            st.coverage.disconnect(now if now - st.proven_ms <= 10_000 else st.proven_ms)
            # Допускаем корзины до конца текущей минуты: последняя неполная получит complete=false.
            bars = st.aggregator.pop_ready(
                now - self._offset_ms + 2 * MINUTE_MS + int(self.timing.finalize_delay_s * 1000),
                self._covers(st, self._offset_ms, now),
            )
            st.pending["trades_1m"].extend(b.as_row() for b in bars)
            self._report_id_gaps(st)
        await self._flush()
        for gap in self._open_gaps():
            self._record_gap(
                gap["stream"],
                gap["symbol"],
                gap["start_ms"],
                now,
                gap["reason"],
                gap["detail"],
            )
        self._event({"type": "stop", "ts_ms": now})
        lost = any(rows for st in self.symbols.values() for rows in st.pending.values())
        if not lost:  # иначе следующий запуск опишет потерю как разрыв после сбоя
            await self._save_heartbeat(stopped_at=now)
        if self._alert_tasks:
            await asyncio.wait(self._alert_tasks, timeout=10)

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

    def _link_up(self, st: SymbolState, link: Link, ws: Any) -> None:
        now = self._now_ms()
        was_up = st.ws_up
        address = getattr(ws, "remote_address", None)
        link.remote = str(address[0]) if address else ""
        link.up = True
        link.up_since_ms = link.last_alive_ms = link.proven_ms = now
        if was_up:
            return  # поток не прерывался; минуты подтверждают только новые сделки
        st.proven_ms = now
        if self._clock_ok:
            st.coverage.connect(now)
        if st.ws_gap is not None:
            self._record_gap("trades", st.symbol, st.ws_gap[0], now, "ws_disconnect", st.ws_gap[1])
            st.ws_gap = None

    def _link_down(self, st: SymbolState, link: Link, detail: str) -> None:
        was_up, link.up = link.up, False
        number = link.index + 1
        if was_up:
            self._event(
                {
                    "type": "ws_reconnect",
                    "symbol": st.symbol,
                    "connection": number,
                    "lived_s": round((link.last_alive_ms - link.up_since_ms) / 1000, 1),
                    "remote": link.remote,
                    "detail": detail,
                }
            )
        if st.ws_up:
            log.info(
                "WebSocket %s #%d (%s): %s; поток идёт по другому соединению",
                st.symbol,
                number,
                link.remote,
                detail,
            )
            return
        st.coverage.disconnect(st.proven_ms)
        if st.ws_gap is None:
            st.ws_gap = (st.proven_ms or self._started_ms, detail)
        else:
            st.ws_gap = (st.ws_gap[0], detail)
        log.warning("WebSocket %s #%d (%s): %s", st.symbol, number, link.remote, detail)

    async def _trades_loop(self, st: SymbolState, link: Link) -> None:
        t = self.timing
        backoff = t.backoff_start_s
        await self._sleep(t.stagger_s * link.index)
        while True:
            try:
                async with self._connect(
                    self.ws_url,
                    proxy=None,
                    open_timeout=10,
                    ping_interval=None,
                    close_timeout=1,  # замершее соединение не ждём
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
                    await asyncio.wait_for(self._wait_ack(ws, st, link), timeout=t.ack_timeout_s)
                    self._link_up(st, link, ws)
                    backoff = t.backoff_start_s
                    await self._read_trades(ws, st, link)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._link_down(st, link, f"{type(exc).__name__}: {exc}")
            await self._sleep(backoff)
            backoff = min(backoff * 2, t.backoff_max_s)

    async def _wait_ack(self, ws: Any, st: SymbolState, link: Link) -> None:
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
            self._handle_text(st, link, text, self._now_ms())  # сделки раньше ответа

    async def _read_trades(self, ws: Any, st: SymbolState, link: Link) -> None:
        silence_ms = int(self.timing.silence_s * 1000)
        no_trades_ms = int(self.timing.no_trades_s * 1000)
        poll = min(self.timing.silence_s, self.timing.tick_s)
        while True:
            if self._now_ms() - link.proven_ms > no_trades_ms:
                raise TimeoutError(f"нет сделок дольше {self.timing.no_trades_s:g} с")
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=poll)
            except TimeoutError:
                if self._now_ms() - link.last_alive_ms > silence_ms:
                    raise TimeoutError(
                        f"тишина в потоке дольше {self.timing.silence_s:g} с"
                    ) from None
                continue
            now = self._now_ms()
            link.last_alive_ms = now
            text = decode_message(raw)
            if text.strip().lower() == "ping":
                await ws.send("Pong")
                continue
            self._handle_text(st, link, text, now)

    def _handle_text(self, st: SymbolState, link: Link, text: str, recv_ms: int) -> None:
        try:
            trades = parse_trade_message(text, st.symbol)
        except TradeParseError as exc:
            self._parse_errors += 1
            if self._parse_errors <= 20:
                self._event({"type": "parse_error", "symbol": st.symbol, "detail": str(exc)[:300]})
            return
        if not trades:
            return
        link.proven_ms = recv_ms
        results = [st.aggregator.add(trade, recv_ms) for trade in trades]
        if any(result != "duplicate" for result in results):
            st.proven_ms = recv_ms

    def _report_id_gaps(self, st: SymbolState) -> None:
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
        tracker = st.rest["funding"]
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
                    # конец разрыва по ответу, а не по отправке запроса: повторы внутри клиента
                    # длятся секунды, и занижать потерю нельзя
                    self._record_gap(
                        "funding", st.symbol, gap[0], self._now_ms(), "rest_error", gap[2]
                    )
            await self._sleep(self.timing.funding_s)

    async def _oi_loop(self, st: SymbolState) -> None:
        tracker = st.rest["oi"]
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
                    self._record_gap("oi", st.symbol, gap[0], self._now_ms(), "rest_error", gap[2])
            await self._sleep(self.timing.oi_s)

    # --------------------------------------------------------------- общие циклы

    @staticmethod
    def _covers(st: SymbolState, off: int, now: int) -> Callable[[int, int], bool]:
        """Функция «был ли рекордер подключён всю минуту» в часах биржи (с учётом смещения)."""

        def covers(start_ms: int, end_ms: int) -> bool:
            return st.coverage.covers(start_ms + off, end_ms + off, now)

        return covers

    async def _finalize_loop(self) -> None:
        while True:
            now = self._now_ms()
            # Измеренное смещение применяется и при «плохих» часах: иначе спешащие часы
            # закрывали бы минуты раньше сделок.
            off = self._offset_ms
            delay_ms = int(self.timing.finalize_delay_s * 1000)
            for st in self.symbols.values():
                horizon = now - off
                if st.ws_up:  # минута закрывается только после сделки из следующей
                    horizon = min(horizon, st.proven_ms - off + delay_ms)
                bars = st.aggregator.pop_ready(horizon, self._covers(st, off, now))
                self._report_id_gaps(st)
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
            started = self._now_ms()
            snapshots: list[tuple[str, str, list[dict[str, Any]]]] = []
            for st in self.symbols.values():
                for stream, rows in st.pending.items():
                    if rows:
                        snapshots.append((st.symbol, stream, list(rows)))
                        rows.clear()
            failed = []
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
            if failed:
                self._alert(
                    "flush",
                    "SqueezeLab recorder: данные не пишутся на диск (проверь диск и место); "
                    "накопленное держится в памяти",
                )
            else:
                self._flushed_ms = started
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
            await self._save_heartbeat()
            self._alert_open_gaps(now)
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

    def _alert_open_gaps(self, now: int) -> None:
        """Тревога, пока разрыв идёт: ждать восстановления нельзя, данные теряются сейчас."""
        for gap in self._open_gaps():
            minutes = (now - gap["start_ms"]) / 60_000
            if minutes * 60 < self.cfg.gap_alert_after_s:
                continue
            if gap["reason"] == "clock":
                text = (
                    f"SqueezeLab recorder: часы расходятся с биржей уже {minutes:.0f} мин; "
                    f"сделки {gap['symbol']} пишутся, но минуты помечаются неполными"
                )
            else:
                text = (
                    f"SqueezeLab recorder: разрыв {gap['stream']} {gap['symbol']} идёт уже "
                    f"{minutes:.0f} мин: {gap['detail']}"
                )
            self._alert(f"gap:{gap['stream']}:{gap['symbol']}", text)

    async def _measure_offset(self) -> tuple[int, int] | None:
        """(время ответа, расхождение) по самому быстрому из нескольких запросов.

        Клиент сам повторяет запрос с паузами, и такая задержка выглядела бы как расхождение
        часов на половину своей длины.
        """
        best: tuple[int, int] | None = None
        for _ in range(CLOCK_SAMPLES):
            t0 = self._now_ms()
            try:
                server = await asyncio.to_thread(fetch_server_time, self.rest)
            except BingXError as exc:
                log.warning("время биржи не получено: %s", exc)
                continue
            t1 = self._now_ms()
            sample = (t1 - t0, (t0 + t1) // 2 - server)
            if best is None or sample[0] < best[0]:
                best = sample
            if sample[0] <= CLOCK_MAX_RTT_MS and abs(sample[1]) <= self.cfg.clock_max_offset_ms:
                break
        return best

    async def _check_clock(self) -> bool:
        """True, если часы сверены и в порядке; иначе сверку надо скоро повторить."""
        best = await self._measure_offset()
        if best is None:
            return False
        rtt, offset = best
        if rtt > CLOCK_MAX_RTT_MS:
            log.warning("сверка часов не принята: ответ биржи шёл %d мс", rtt)
            return False
        self._apply_clock(offset, self._now_ms(), rtt)
        return self._clock_ok

    async def _clock_loop(self) -> None:
        while True:
            ok = await self._check_clock()
            t = self.timing
            await self._sleep(t.clock_s if ok else min(t.clock_retry_s, t.clock_s))

    def _apply_clock(self, offset_ms: int, now: int, rtt_ms: int) -> None:
        self._offset_ms = offset_ms
        bad = abs(offset_ms) > self.cfg.clock_max_offset_ms
        if bad and self._clock_ok:
            self._clock_ok = False
            self._clock_bad_since = now
            for st in self.symbols.values():
                st.coverage.disconnect(now)
            self._event(
                {
                    "type": "clock",
                    "state": "bad",
                    "offset_ms": offset_ms,
                    "rtt_ms": rtt_ms,
                    "ts_ms": now,
                }
            )
            self._alert(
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
                self._record_gap(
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
                    self._alert(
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
