"""Тесты P01-T05: разбор сообщений, минутные корзины сделок, покрытие, OI, опрос REST."""

from __future__ import annotations

import json

import httpx
import pytest

from squeezelab.data.bingx_rest import (
    BingXAPIError,
    BingXHTTPError,
    BingXParseError,
    BingXPublicClient,
)
from squeezelab.data.recorder_core import (
    MINUTE_MS,
    CoverageTracker,
    RestTracker,
    Trade,
    TradeAggregator,
    TradeParseError,
    derive_oi,
    fetch_last_price,
    fetch_open_interest,
    fetch_premium,
    fetch_server_time,
    parse_trade_message,
)

SYMBOL = "BNB-USDT"
M0 = 1_795_896_600_000  # граница минуты (кратно 60000)
assert M0 % MINUTE_MS == 0


def trade(
    trade_id: int,
    minute: int = M0,
    offset_ms: int = 0,
    qty: float = 1.0,
    price: float = 500.0,
    maker_buyer: bool = False,
) -> Trade:
    return Trade(trade_id, qty, price, minute + offset_ms, maker_buyer)


def message(items: object, symbol: str = SYMBOL) -> str:
    return json.dumps({"code": 0, "dataType": f"{symbol}@trade", "data": items})


def covered(_start: int, _end: int) -> bool:
    return True


def uncovered(_start: int, _end: int) -> bool:
    return False


# ------------------------------------------------------------------------ разбор


def test_parse_trade_message_list_and_single_object() -> None:
    raw = [
        {"t": "351248527", "q": "0.07", "p": "550.17", "T": 1795896632954, "m": True, "s": SYMBOL},
        {"t": "351248529", "q": "0.11", "p": "550.18", "T": 1795896632954, "m": False, "s": SYMBOL},
    ]
    trades = parse_trade_message(message(raw), SYMBOL)
    assert trades == [
        Trade(351248527, 0.07, 550.17, 1795896632954, True),
        Trade(351248529, 0.11, 550.18, 1795896632954, False),
    ]
    assert trades is not None
    assert parse_trade_message(message(raw[0]), SYMBOL) == trades[:1]  # одиночный объект data


def test_aggressor_rule_buyer_maker_means_sell() -> None:
    assert Trade(1, 1, 1, 0, True).aggressor == "sell"  # m=true: покупатель мейкер, бьют по bid
    assert Trade(1, 1, 1, 0, False).aggressor == "buy"  # m=false: бьют по ask


def test_boolean_m_may_come_as_a_string() -> None:
    raw = [{"t": 1, "q": "1", "p": "1", "T": 1, "m": "true"}]
    parsed = parse_trade_message(message(raw), SYMBOL)
    assert parsed is not None
    assert parsed[0].buyer_is_maker is True


@pytest.mark.parametrize(
    "text",
    [
        "Ping",
        "не json",
        "[]",
        json.dumps({"code": 0, "id": "x", "data": None}),
        message([], "ETH-USDT"),
    ],
)
def test_other_messages_are_not_trades(text: str) -> None:
    result = parse_trade_message(text, SYMBOL)
    assert result is None or result == []


@pytest.mark.parametrize(
    "items",
    [
        [{"t": "1", "q": "1", "p": "1", "T": 1}],  # нет m
        [{"t": "x", "q": "1", "p": "1", "T": 1, "m": True}],  # id не число
        [{"t": "1", "q": "1", "p": "1", "T": 1, "m": "maybe"}],
        "строка",
    ],
)
def test_malformed_trades_raise(items: object) -> None:
    with pytest.raises(TradeParseError):
        parse_trade_message(message(items), SYMBOL)


# --------------------------------------------------------------------- корзины


def test_bucket_sums_sides_notional_counts_and_last_receive_time() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=5000)
    agg.add(trade(1, qty=2.0, price=500.0, maker_buyer=False), recv_ms=M0 + 1000)  # покупка
    agg.add(trade(2, qty=1.5, price=501.0, maker_buyer=True), recv_ms=M0 + 3000)  # продажа
    agg.add(trade(3, qty=0.5, price=502.0, maker_buyer=False), recv_ms=M0 + 2000)
    (bar,) = agg.pop_ready(M0 + MINUTE_MS + 5000, covered)
    assert bar.ts_min == M0
    assert (bar.buy_qty, bar.sell_qty) == (2.5, 1.5)
    assert bar.buy_notional == pytest.approx(2.0 * 500 + 0.5 * 502)
    assert bar.sell_notional == pytest.approx(1.5 * 501)
    assert (bar.buy_n, bar.sell_n) == (2, 1)
    assert bar.ts_recv_last_ms == M0 + 3000
    assert bar.complete is True
    assert set(bar.as_row()) == {
        "ts_min",
        "buy_qty",
        "sell_qty",
        "buy_notional",
        "sell_notional",
        "buy_n",
        "sell_n",
        "complete",
        "ts_recv_last_ms",
    }


def test_bucket_is_finalized_only_after_the_delay() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=5000)
    agg.add(trade(1), recv_ms=M0)
    assert agg.pop_ready(M0 + MINUTE_MS + 4999, covered) == []
    assert len(agg.pop_ready(M0 + MINUTE_MS + 5000, covered)) == 1
    assert agg.next_minute == M0 + MINUTE_MS


def test_zero_delay_finalizes_at_the_end_of_the_minute() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=0)
    agg.add(trade(1), recv_ms=M0)
    assert len(agg.pop_ready(M0 + MINUTE_MS, covered)) == 1


def test_minute_without_trades_is_zeros_when_fully_covered_and_absent_otherwise() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=0)
    (bar,) = agg.pop_ready(M0 + MINUTE_MS, covered)
    assert (bar.buy_qty, bar.sell_qty, bar.buy_n, bar.sell_n) == (0.0, 0.0, 0, 0)
    assert bar.complete is True
    agg2 = TradeAggregator(M0, finalize_delay_ms=0)
    assert agg2.pop_ready(M0 + 5 * MINUTE_MS, uncovered) == []  # пропуски нулями не заполняются
    assert agg2.next_minute == M0 + 5 * MINUTE_MS


def test_partial_coverage_with_trades_is_incomplete() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=0)
    agg.add(trade(1), recv_ms=M0)
    (bar,) = agg.pop_ready(M0 + MINUTE_MS, uncovered)
    assert bar.complete is False
    assert bar.buy_n == 1


def test_several_minutes_are_returned_in_order() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=0)
    agg.add(trade(1, M0), recv_ms=M0)
    agg.add(trade(2, M0 + 2 * MINUTE_MS), recv_ms=M0)
    bars = agg.pop_ready(M0 + 3 * MINUTE_MS, covered)
    assert [b.ts_min for b in bars] == [M0, M0 + MINUTE_MS, M0 + 2 * MINUTE_MS]
    assert [b.buy_n for b in bars] == [1, 0, 1]


def test_duplicate_trade_ids_are_ignored() -> None:
    agg = TradeAggregator(M0)
    assert agg.add(trade(1), recv_ms=0) == "ok"
    assert agg.add(trade(1), recv_ms=0) == "duplicate"
    assert agg.stats.duplicates == 1
    assert agg.stats.trades == 1


def test_late_trade_after_finalization_is_counted_but_not_added() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=0)
    agg.add(trade(1, qty=1.0), recv_ms=M0)
    (bar,) = agg.pop_ready(M0 + MINUTE_MS, covered)
    assert agg.add(trade(2, M0, 10), recv_ms=M0 + MINUTE_MS + 9000) == "late"
    assert agg.stats.late == 1
    assert bar.buy_qty == 1.0  # записанная строка не меняется
    assert agg.pop_ready(M0 + 2 * MINUTE_MS, covered)[0].buy_n == 0


def test_late_message_inside_the_delay_is_still_counted() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=5000)
    agg.add(trade(1), recv_ms=M0)
    assert agg.add(trade(2, M0, 59_000), recv_ms=M0 + MINUTE_MS + 3000) == "ok"  # выдержка помогла
    (bar,) = agg.pop_ready(M0 + MINUTE_MS + 5000, covered)
    assert bar.buy_n == 2
    assert bar.ts_recv_last_ms == M0 + MINUTE_MS + 3000


def test_gap_in_trade_ids_marks_both_neighbouring_minutes_incomplete() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=0)
    agg.add(trade(10, M0), recv_ms=0)
    agg.add(trade(11, M0 + MINUTE_MS), recv_ms=0)
    agg.add(trade(15, M0 + MINUTE_MS, 5000), recv_ms=0)  # пропущены 12, 13, 14
    assert agg.stats.id_gaps == 0  # ещё ждём: сделки могли опоздать
    bars = agg.pop_ready(M0 + 2 * MINUTE_MS, covered)
    assert (agg.stats.id_gaps, agg.stats.missing_ids) == (1, 3)
    assert [b.complete for b in bars] == [True, False]  # минута M0 цела, M0+1 потеряла сделки


def test_id_gap_between_minutes_marks_the_previous_minute_too() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=0)
    agg.add(trade(10, M0), recv_ms=0)
    agg.add(trade(20, M0 + MINUTE_MS), recv_ms=0)
    assert [b.complete for b in agg.pop_ready(M0 + 2 * MINUTE_MS, covered)] == [False, False]


def test_mark_incomplete_ignores_finalized_minutes() -> None:
    agg = TradeAggregator(M0, finalize_delay_ms=0)
    agg.add(trade(1), recv_ms=0)
    agg.pop_ready(M0 + MINUTE_MS, covered)
    agg.mark_incomplete(M0)  # уже записана: без эффекта
    agg.mark_incomplete(M0 + MINUTE_MS)
    (bar,) = agg.pop_ready(M0 + 2 * MINUTE_MS, covered)
    assert bar.complete is False


def test_unaligned_first_minute_is_rejected() -> None:
    with pytest.raises(ValueError, match="границе минуты"):
        TradeAggregator(M0 + 1)


def test_id_memory_is_bounded() -> None:
    agg = TradeAggregator(M0, id_memory=3)
    for tid in range(1, 8):
        agg.add(trade(tid), recv_ms=0)
    assert len(agg._seen) == 3
    assert agg.add(trade(7), recv_ms=0) == "duplicate"


# ---------------------------------------------------------------------- покрытие


def test_coverage_requires_one_continuous_connection() -> None:
    cov = CoverageTracker()
    cov.connect(1000)
    assert cov.connected
    assert cov.covers(1000, 2000, now_ms=2000)
    assert not cov.covers(1000, 2000, now_ms=1999)  # минута ещё не закончилась
    assert not cov.covers(999, 2000, now_ms=5000)  # подключились позже начала
    cov.disconnect(3000)
    assert not cov.connected
    assert cov.covers(1000, 3000, now_ms=9000)
    assert not cov.covers(1000, 3001, now_ms=9000)
    cov.connect(3500)
    assert not cov.covers(2500, 4500, now_ms=9000)  # разрыв внутри отрезка
    assert cov.covers(3500, 4500, now_ms=9000)


def test_coverage_connect_is_idempotent_and_prune_drops_old_intervals() -> None:
    cov = CoverageTracker()
    cov.connect(100)
    cov.connect(500)  # повтор не сдвигает начало
    cov.disconnect(900)
    cov.disconnect(950)  # повтор без эффекта
    assert cov.covers(100, 900, now_ms=10_000)
    cov.prune(1000)
    assert not cov.covers(100, 900, now_ms=10_000)


# --------------------------------------------------------------------------- OI


def test_derive_oi_usdt_unit() -> None:
    d = derive_oi(12_383_721.87, 550.0, "usdt")
    assert d.notional == 12_383_721.87
    assert d.notional_derived is False
    assert d.qty == pytest.approx(12_383_721.87 / 550.0)
    assert d.qty_derived is True


def test_derive_oi_base_unit() -> None:
    d = derive_oi(22_000.0, 550.0, "base")
    assert (d.qty, d.qty_derived) == (22_000.0, False)
    assert d.notional == pytest.approx(22_000.0 * 550.0)
    assert d.notional_derived is True


def test_derive_oi_without_price_or_unknown_unit() -> None:
    assert derive_oi(100.0, None, "usdt").qty is None
    assert derive_oi(100.0, None, "usdt").notional == 100.0
    assert derive_oi(100.0, 0.0, "base").notional is None
    d = derive_oi(100.0, 550.0, "contracts")
    assert (d.qty, d.notional, d.qty_derived, d.notional_derived) == (None, None, False, False)


# -------------------------------------------------------------------- RestTracker


def test_rest_tracker_describes_a_failure_series_once() -> None:
    tracker = RestTracker("oi", SYMBOL)
    assert tracker.ok(1000) is None  # без сбоев разрыва нет
    tracker.fail(2000, "первая ошибка")
    tracker.fail(3000, "последняя ошибка")
    assert tracker.ok(4000) == (1000, 4000, "последняя ошибка")
    assert tracker.ok(5000) is None


def test_rest_tracker_gap_starts_at_first_failure_when_there_was_no_success() -> None:
    tracker = RestTracker("oi", SYMBOL)
    tracker.fail(2000, "нет сети")
    assert tracker.ok(3000) == (2000, 3000, "нет сети")


# -------------------------------------------------------------------------- REST


def api(routes: dict[str, httpx.Response]) -> BingXPublicClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(request.url.path, httpx.Response(404, text="нет"))

    return BingXPublicClient(transport=httpx.MockTransport(handler), sleep=lambda _s: None)


def ok(data: object) -> httpx.Response:
    return httpx.Response(200, json={"code": 0, "msg": "", "data": data})


def test_fetch_open_interest() -> None:
    client = api(
        {
            "/openApi/swap/v2/quote/openInterest": ok(
                {"openInterest": "12383721.87", "symbol": SYMBOL, "time": 123}
            )
        }
    )
    sample = fetch_open_interest(client, SYMBOL)
    assert (sample.raw, sample.ts_exchange) == (12383721.87, 123)


@pytest.mark.parametrize("data", [{"symbol": SYMBOL}, {"openInterest": "много"}, [1, 2], None])
def test_fetch_open_interest_rejects_bad_payloads(data: object) -> None:
    client = api({"/openApi/swap/v2/quote/openInterest": ok(data)})
    with pytest.raises(BingXParseError):
        fetch_open_interest(client, SYMBOL)


def test_fetch_premium_from_object_and_from_list() -> None:
    body = {
        "symbol": SYMBOL,
        "markPrice": "550.23",
        "indexPrice": "550.41",
        "lastFundingRate": "0.000083",
        "nextFundingTime": 1795910400000,
        "fundingIntervalHours": 8,
        "updateTime": 1795881600000,
    }
    for data in (body, [{"symbol": "ETH-USDT", "markPrice": "1"}, body]):
        sample = fetch_premium(api({"/openApi/swap/v2/quote/premiumIndex": ok(data)}), SYMBOL)
        assert sample.mark_price == 550.23
        assert sample.index_price == 550.41
        assert sample.last_funding_rate == 0.000083
        assert sample.next_funding_time == 1795910400000
        assert sample.funding_interval_h == 8.0
        assert sample.ts_update == 1795881600000


def test_fetch_premium_tolerates_missing_optional_fields_but_needs_mark_price() -> None:
    minimal = fetch_premium(
        api({"/openApi/swap/v2/quote/premiumIndex": ok({"markPrice": "1"})}), SYMBOL
    )
    assert minimal.last_funding_rate is None
    with pytest.raises(BingXParseError):
        fetch_premium(api({"/openApi/swap/v2/quote/premiumIndex": ok({"symbol": SYMBOL})}), SYMBOL)
    with pytest.raises(BingXParseError):
        fetch_premium(
            api({"/openApi/swap/v2/quote/premiumIndex": ok([{"symbol": "X-USDT"}])}), SYMBOL
        )


def test_fetch_last_price_and_server_time() -> None:
    client = api(
        {
            "/openApi/swap/v2/quote/price": ok({"symbol": SYMBOL, "price": "550.18"}),
            "/openApi/swap/v2/server/time": ok({"serverTime": 1795896627653}),
        }
    )
    assert fetch_last_price(client, SYMBOL) == 550.18
    assert fetch_server_time(client) == 1795896627653
    with pytest.raises(BingXParseError):
        fetch_last_price(api({"/openApi/swap/v2/quote/price": ok({})}), SYMBOL)
    with pytest.raises(BingXParseError):
        fetch_server_time(api({"/openApi/swap/v2/server/time": ok({"x": 1})}))


def test_rest_errors_are_typed() -> None:
    client = api(
        {
            "/openApi/swap/v2/quote/price": httpx.Response(
                200, json={"code": 100410, "msg": "retry"}
            ),
            "/openApi/swap/v2/server/time": httpx.Response(200, text="не json"),
        }
    )
    with pytest.raises(BingXAPIError):
        fetch_last_price(client, SYMBOL)
    with pytest.raises(BingXParseError):
        fetch_server_time(client)
    with pytest.raises(BingXHTTPError):
        fetch_open_interest(client, SYMBOL)  # 404


def test_id_gap_marks_every_minute_between_the_neighbouring_trades() -> None:
    agg = TradeAggregator(M0)
    agg.add(trade(1), recv_ms=0)
    agg.add(trade(9, minute=M0 + 2 * MINUTE_MS), recv_ms=0)
    bars = agg.pop_ready(M0 + 4 * MINUTE_MS, covered)
    assert [bar.complete for bar in bars] == [False, False, False]


def test_out_of_order_trade_is_not_a_loss() -> None:
    agg = TradeAggregator(M0)
    for trade_id in (1, 3, 2, 4):
        agg.add(trade(trade_id), recv_ms=0)
    (bar,) = agg.pop_ready(M0 + MINUTE_MS + 5_000, covered)
    assert (bar.complete, bar.buy_n + bar.sell_n) == (True, 4)
    assert (agg.stats.id_gaps, agg.stats.missing_ids) == (0, 0)


def test_partly_filled_hole_counts_only_what_never_came() -> None:
    agg = TradeAggregator(M0)
    agg.add(trade(1), recv_ms=0)
    agg.add(trade(6, minute=M0 + MINUTE_MS), recv_ms=0)
    agg.add(trade(3), recv_ms=0)  # из 2..5 пришла только 3
    bars = agg.pop_ready(M0 + 3 * MINUTE_MS, covered)
    assert [bar.complete for bar in bars] == [False, False]
    assert (agg.stats.id_gaps, agg.stats.missing_ids) == (2, 3)
