"""Тесты P01-T05: отчёт по записи рекордера и команда record-report."""

from __future__ import annotations

from pathlib import Path

import pytest

from squeezelab.app.cli import main
from squeezelab.data.models import Candle
from squeezelab.data.recorder_core import MINUTE_MS
from squeezelab.data.recorder_report import build_report
from squeezelab.data.recorder_store import EventLog, SegmentStore
from squeezelab.data.store import CandleStore

SYMBOL = "BNB-USDT"
M0 = 1_795_896_600_000
REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"


def fill(data_dir: Path, minutes: int = 120) -> None:
    bars, oi, candles = [], [], []
    for i in range(minutes):
        ts = M0 + i * MINUTE_MS
        price = 500.0 + (i % 7)
        bars.append(
            {
                "ts_min": ts,
                "buy_qty": 6.0,
                "sell_qty": 4.0,
                "buy_notional": 6.0 * price,
                "sell_notional": 4.0 * price,
                "buy_n": 3,
                "sell_n": 2,
                "complete": i != 5,
                "ts_recv_last_ms": ts + 59_000,
            }
        )
        oi.append(
            {
                "ts_local": ts,
                "ts_exchange": ts,
                "oi_raw": 20_000.0 * price,  # значение в USDT: наклон по цене равен 1
                "oi_unit": "usdt",
                "oi_qty": 20_000.0,
                "oi_notional": 20_000.0 * price,
                "oi_qty_derived": True,
                "oi_notional_derived": False,
                "price": price,
                "price_kind": "mark",
            }
        )
        candles.append(Candle(ts, 500.0, 502.0, 499.0, 501.0, 10.0))
    SegmentStore(data_dir, "trades_1m").append(SYMBOL, bars)
    SegmentStore(data_dir, "oi").append(SYMBOL, oi)
    CandleStore(data_dir).write(SYMBOL, "1m", candles)
    EventLog(data_dir).append(
        {
            "type": "gap",
            "stream": "trades",
            "reason": "ws_disconnect",
            "start_ms": M0,
            "end_ms": M0 + 90_000,
            "duration_s": 90.0,
            "ts_ms": M0 + 90_000,
        }
    )


def test_report_shows_completeness_reconciliation_and_gaps(tmp_path: Path) -> None:
    fill(tmp_path)
    text, has_data = build_report(tmp_path, SYMBOL)
    assert has_data
    assert "минут в периоде 120: целых 119" in text
    assert "общих целых минут: 119" in text
    assert "медиана 1.000000" in text
    assert "минут без сделок при volume > 0: 0" in text
    assert "совпал с направлением свечи: 100.0 %" in text
    assert "наклон по цене: 1.00 по 119 шагам" in text
    assert "разрыв trades (ws_disconnect): 1 шт, всего 90 с" in text


def test_cli_record_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SQUEEZELAB_DATA_DIR", str(tmp_path))
    args = ["record-report", "--config-dir", str(REPO_CONFIG)]
    assert main(args) == 1  # записи ещё нет
    assert "нет данных" in capsys.readouterr().out
    fill(tmp_path, minutes=10)
    assert main(args) == 0
    assert "мало данных (9 шагов" in capsys.readouterr().out
    assert main([*args, "--start", "вчера"]) == 2
