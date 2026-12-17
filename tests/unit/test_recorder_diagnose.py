"""Тесты P01-T08: диагностика объёма и единицы OI по данным рекордера."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from squeezelab.app.cli import main
from squeezelab.data.models import Candle
from squeezelab.data.recorder_core import MINUTE_MS
from squeezelab.data.recorder_diagnose import (
    build_diagnose,
    pearson,
    quantile,
    slope_with_error,
)
from squeezelab.data.recorder_store import EventLog, SegmentStore
from squeezelab.data.store import CandleStore

SYMBOL = "BNB-USDT"
M0 = 1_795_896_000_000  # граница минуты и часа
REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"


def write_minutes(data_dir: Path, volumes: list[float], quantities: list[float]) -> None:
    bars, candles = [], []
    for i, (volume, qty) in enumerate(zip(volumes, quantities, strict=True)):
        ts = M0 + i * MINUTE_MS
        bars.append(
            {
                "ts_min": ts,
                "buy_qty": qty * 0.6,
                "sell_qty": qty * 0.4,
                "buy_notional": qty * 0.6 * 500,
                "sell_notional": qty * 0.4 * 500,
                "buy_n": 3,
                "sell_n": 2,
                "complete": True,
                "ts_recv_last_ms": ts + 58_000,
            }
        )
        candles.append(Candle(ts, 500.0, 501.0, 499.0, 500.0, volume))
    SegmentStore(data_dir, "trades_1m").append(SYMBOL, bars)
    CandleStore(data_dir).write(SYMBOL, "1m", candles)


def write_oi(data_dir: Path, raw_values: list[float], prices: list[float], unit: str) -> None:
    rows = []
    for i, (raw, price) in enumerate(zip(raw_values, prices, strict=True)):
        rows.append(
            {
                "ts_local": M0 + i * MINUTE_MS + 5_000,
                "ts_exchange": 0,
                "oi_raw": raw,
                "oi_unit": unit,
                "oi_qty": raw / price,  # как при настройке usdt
                "oi_notional": raw,
                "oi_qty_derived": True,
                "oi_notional_derived": False,
                "price": price,
                "price_kind": "mark",
            }
        )
    SegmentStore(data_dir, "oi").append(SYMBOL, rows)


def text(data_dir: Path) -> str:
    lines, has_data = build_diagnose(data_dir, SYMBOL)
    assert has_data
    return "\n".join(lines)


def test_helpers() -> None:
    assert quantile([1, 2, 3, 4], 0.5) == 2.5
    assert pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert pearson([1, 1, 1], [1, 2, 3]) is None
    slope, error = slope_with_error([1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 10.1]) or (0, 0)
    assert slope == pytest.approx(2.0, abs=0.1)
    assert error < 0.1


def test_boundary_shift_is_told_from_loss(tmp_path: Path) -> None:
    rng = random.Random(7)  # noqa: S311
    count = 600
    volumes = [10.0 + (i % 5) for i in range(count)]
    shift = [rng.uniform(0, 0.5) for _ in range(count + 1)]  # объём, ушедший в соседнюю минуту
    quantities = [volumes[i] - shift[i + 1] + shift[i] for i in range(count)]
    write_minutes(tmp_path, volumes, quantities)
    report = text(tmp_path)
    assert "вне допуска 1 %" in report
    assert "похоже на сдвиг объёма между соседними минутами" in report
    assert "есть и потеря" not in report


def test_constant_loss_with_late_trades_is_reported_as_loss(tmp_path: Path) -> None:
    count = 200
    volumes = [10.0] * count
    write_minutes(tmp_path, volumes, [v * 0.97 for v in volumes])
    events = EventLog(tmp_path)
    events.append(
        {
            "type": "trade_stats",
            "symbol": SYMBOL,
            "ts_ms": M0,
            "trades": 1000,
            "late": 0,
            "duplicates": 500,
            "id_gaps": 0,
            "missing_ids": 0,
        }
    )
    events.append(
        {
            "type": "trade_stats",
            "symbol": SYMBOL,
            "ts_ms": M0 + 60_000,
            "trades": 2000,
            "late": 40,
            "duplicates": 900,
            "id_gaps": 0,
            "missing_ids": 0,
        }
    )
    report = text(tmp_path)
    assert "опоздавшие сделки" in report
    assert "40 из 2000" in report
    assert "есть и потеря" in report
    assert "похоже на сдвиг" not in report


def test_oi_in_usdt_has_slope_one(tmp_path: Path) -> None:
    rng = random.Random(11)  # noqa: S311
    prices, quantity, raw = [500.0], 20_000.0, []
    for _ in range(400):
        prices.append(prices[-1] * math.exp(rng.gauss(0, 0.001)))
        quantity *= math.exp(rng.gauss(0, 0.0002))
        raw.append(quantity * prices[-1])
    write_oi(tmp_path, raw, prices[1:], "usdt")
    report = text(tmp_path)
    assert "значение в USDT" in report
    assert "целых значений" in report


def test_oi_in_coins_has_slope_zero(tmp_path: Path) -> None:
    rng = random.Random(13)  # noqa: S311
    prices, quantity, raw = [500.0], 20_000.0, []
    for _ in range(400):
        prices.append(prices[-1] * math.exp(rng.gauss(0, 0.001)))
        quantity *= math.exp(rng.gauss(0, 0.0002))
        raw.append(quantity)
    write_oi(tmp_path, raw, prices[1:], "usdt")  # настройка неверна: рассчитанное oi_qty ломается
    report = text(tmp_path)
    assert "значение в монетах или контрактах" in report


def test_no_data_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lines, has_data = build_diagnose(tmp_path, SYMBOL)
    assert not has_data
    assert "нет записанных данных" in lines[-1]
    monkeypatch.setenv("SQUEEZELAB_DATA_DIR", str(tmp_path))
    args = ["record-diagnose", "--config-dir", str(REPO_CONFIG)]
    assert main(args) == 1
    write_minutes(tmp_path, [10.0] * 40, [10.0] * 40)
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Диагностика данных рекордера" in out
    reports = list((tmp_path / "reports").glob("record_diagnose_*.md"))
    assert len(reports) == 1
    assert main([*args, "--start", "вчера"]) == 2
