
import pandas as pd

from fxbot.data import resample, synthetic
from fxbot.kfx_strategy import (
    _confirmed_pivots,
    _event_after_zone,
    _first_touch,
    _rank_pois,
    evaluate_kfx,
)


def test_pivot_is_not_confirmed_before_right_side_candles_exist():
    idx = pd.date_range("2026-01-01", periods=9, freq="5min", tz="UTC")
    highs = [2, 3, 4, 5, 10, 5, 4, 3, 2]
    lows = [0, 1, 2, 3, 4, 2, 1, 0, -1]

    df = pd.DataFrame(
        {
            "open": [1.0] * 9,
            "high": highs,
            "low": lows,
            "close": [1.0] * 9,
        },
        index=idx,
    )

    highs_early, _ = _confirmed_pivots(df, n=2, as_of=5)
    highs_confirmed, _ = _confirmed_pivots(df, n=2, as_of=6)

    assert 4 not in highs_early
    assert 4 in highs_confirmed


def test_first_touch_returns_the_earliest_poi_interaction():
    idx = pd.date_range("2026-01-01", periods=4, freq="5min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [1.30, 1.25, 1.20, 1.18],
            "high": [1.35, 1.28, 1.24, 1.22],
            "low": [1.26, 1.19, 1.15, 1.12],
            "close": [1.31, 1.22, 1.18, 1.15],
        },
        index=idx,
    )

    zone = {
        "bottom": 1.16,
        "top": 1.23,
        "available_time": idx[0].isoformat(),
    }

    touch = _first_touch(df, zone)

    assert touch is not None
    assert touch["index"] == 1
    assert touch["time"] == idx[1].isoformat()


def test_inducement_must_be_confirmed_after_poi_is_available():
    idx = pd.date_range("2026-01-01", periods=5, freq="5min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [1.0] * 5,
            "high": [1.1] * 5,
            "low": [0.9] * 5,
            "close": [1.0] * 5,
        },
        index=idx,
    )

    event = {"index": 2}

    # The event candle closes at idx[3].
    assert _event_after_zone(event, df, 5, idx[3].isoformat())
    assert not _event_after_zone(event, df, 5, idx[4].isoformat())


def test_overlapping_poi_families_rank_above_a_standalone_poi():
    zones = [
        {
            "kind": "FVG", "side": 1,
            "bottom": 1.10, "top": 1.20, "index": 10,
        },
        {
            "kind": "OB", "side": 1,
            "bottom": 1.15, "top": 1.25, "index": 9,
        },
        {
            "kind": "SD", "side": 1,
            "bottom": 1.40, "top": 1.50, "index": 11,
        },
    ]

    ranked = _rank_pois(zones, 1.18)

    assert len(ranked) == 3
    assert len(ranked[0][4]) == 2
    assert set(ranked[0][4]) == {"FVG", "OB"}


def test_kfx_evaluation_runs_on_4h_15m_and_5m_frames():
    raw_5m = synthetic("5m", days=30, seed=21, step_min=5)
    frames = {
        "5m": raw_5m,
        "15m": resample(raw_5m, "15m"),
        "4h": resample(raw_5m, "4h"),
    }

    result = evaluate_kfx("EURUSD", frames)

    assert result["state"] in {"WAIT", "BUY", "SELL"}
    assert isinstance(result["signals"], list)

    if result["signal"] is not None:
        assert result["state"] in {"BUY", "SELL"}
        assert result["signal"] == result["signals"][0]
        assert result["signal"]["strategy_key"] == "kfx_smc"
        assert result["signal"]["entry_type"] in {"limit", "market"}
        assert len(result["signal"]["take_profit"]) == 2
  
