
"""KFX SMC entry model.

Closed-candle signal engine:
4H context -> 15M structure and POIs -> 5M inducement and execution.

This is a signal generator only. It does not place or modify broker orders.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import pip_size
from .indicators import atr, pivot_idx
from .zones import find_fvgs, find_obs


PIVOT = 3
STRUCTURE_AGE = 8
POI_LOOKBACK = 160
MIN_BARS = {"4h": 30, "15m": 60, "5m": 40}


def _empty(state="WAIT", reason="No valid setup"):
    return {"state": state, "reason": reason, "signals": [], "signal": None}


def _confirmed_pivots(df, n=PIVOT):
    """Return pivots that have enough candles to their right to be confirmed."""
    highs = pivot_idx(df["high"].to_numpy(), n, "max")
    lows = pivot_idx(df["low"].to_numpy(), n, "min")
    last_confirmable = len(df) - n - 1
    return (
        [i for i in highs if i <= last_confirmable],
        [i for i in lows if i <= last_confirmable],
    )


def _structure_break(df):
    """Find the most recent closed-candle break of a confirmed swing level."""
    highs, lows = _confirmed_pivots(df)
    if len(highs) < 2 or len(lows) < 2:
        return None

    close = df["close"].to_numpy()
    last = len(df) - 1
    start = max(1, last - STRUCTURE_AGE + 1)

    events = []

    for i in range(start, last + 1):
        prior_highs = [p for p in highs if p < i]
        prior_lows = [p for p in lows if p < i]

        if not prior_highs or not prior_lows:
            continue

        high_idx = prior_highs[-1]
        low_idx = prior_lows[-1]
        high_level = float(df["high"].iloc[high_idx])
        low_level = float(df["low"].iloc[low_idx])

        if close[i] > high_level and close[i - 1] <= high_level:
            events.append((i, 1, high_level))

        if close[i] < low_level and close[i - 1] >= low_level:
            events.append((i, -1, low_level))

    if not events:
        return None

    i, side, level = events[-1]

    # Classify BOS / CHOCH from the preceding confirmed swing sequence.
    recent_highs = [p for p in highs if p < i][-2:]
    recent_lows = [p for p in lows if p < i][-2:]

    trend = 0
    if len(recent_highs) == 2 and len(recent_lows) == 2:
        hh = df["high"].iloc[recent_highs[-1]] > df["high"].iloc[recent_highs[-2]]
        hl = df["low"].iloc[recent_lows[-1]] > df["low"].iloc[recent_lows[-2]]
        lh = df["high"].iloc[recent_highs[-1]] < df["high"].iloc[recent_highs[-2]]
        ll = df["low"].iloc[recent_lows[-1]] < df["low"].iloc[recent_lows[-2]]

        if hh and hl:
            trend = 1
        elif lh and ll:
            trend = -1

    kind = "CHOCH" if trend and trend != side else "BOS"

    return {
        "side": side,
        "index": i,
        "time": df.index[i].isoformat(),
        "level": level,
        "kind": kind,
    }


def _supply_demand(df):
    """Basic base-and-displacement supply/demand zones from closed 15M candles."""
    zones = []
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    a = atr(df).to_numpy()

    start = max(2, len(df) - POI_LOOKBACK)

    for i in range(start, len(df) - 1):
        ai = a[i]
        if not np.isfinite(ai) or ai <= 0:
            continue

        body = abs(c[i + 1] - o[i + 1])
        if body < 1.2 * ai:
            continue

        # Bullish displacement from a bearish base candle.
        if c[i] < o[i] and c[i + 1] > h[i] and c[i + 1] > o[i + 1]:
            side = 1
            bottom, top = l[i], h[i]

        # Bearish displacement from a bullish base candle.
        elif c[i] > o[i] and c[i + 1] < l[i] and c[i + 1] < o[i + 1]:
            side = -1
            bottom, top = l[i], h[i]

        else:
            continue

        # A zone is invalid after a later close beyond its far edge.
        later = c[i + 2:]
        if side == 1 and len(later) and np.any(later < bottom):
            continue
        if side == -1 and len(later) and np.any(later > top):
            continue

        zones.append({
            "kind": "SD",
            "side": side,
            "bottom": float(bottom),
            "top": float(top),
            "index": i,
            "time": df.index[i].isoformat(),
        })

    return zones


def _all_pois(df15, side):
    """Build POIs from all three families."""
    found = []

    for z in find_fvgs(df15, keep=30):
        if z["side"] == side:
            found.append({
                "kind": "FVG",
                "side": side,
                "bottom": float(z["bottom"]),
                "top": float(z["top"]),
                "index": max(0, df15.index.get_indexer(
                    [pd.Timestamp(z["t0"])]
                )[0]),
                "time": z["t0"],
            })

    for z in find_obs(df15, keep=30):
        if z["side"] == side:
            found.append({
                "kind": "OB",
                "side": side,
                "bottom": float(z["bottom"]),
                "top": float(z["top"]),
                "index": max(0, df15.index.get_indexer(
                    [pd.Timestamp(z["t0"])]
                )[0]),
                "time": z["t0"],
            })

    found.extend(z for z in _supply_demand(df15) if z["side"] == side)

    # Keep only zones that have not been invalidated by a later 15M close.
    close = df15["close"].to_numpy()
    valid = []

    for z in found:
        later = close[z["index"] + 1:]
        if z["side"] == 1 and len(later) and np.any(later < z["bottom"]):
            continue
        if z["side"] == -1 and len(later) and np.any(later > z["top"]):
            continue
        valid.append(z)

    return valid


def _rank_pois(zones, price):
    """Rank zones by overlapping distinct POI families, freshness, then distance."""
    ranked = []

    for z in zones:
        overlaps = {z["kind"]}
        for other in zones:
            if other is z:
                continue
            intersects = max(z["bottom"], other["bottom"]) <= min(
                z["top"], other["top"]
            )
            if intersects:
                overlaps.add(other["kind"])

        mid = (z["top"] + z["bottom"]) / 2
        ranked.append((
            -len(overlaps),
            -z["index"],
            abs(mid - price),
            z,
            sorted(overlaps),
        ))

    ranked.sort(key=lambda x: (x[0], x[1], x[2]))
    return ranked


def _sweep_reclaim(df, side, before_index=None):
    """Detect sweep of an internal pivot followed by a close through opposing structure.

    This is a deterministic initial PBID / Leg ID definition. Only confirmed pivots
    and completed candles are considered.
    """
    highs, lows = _confirmed_pivots(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    end = len(df) - 1 if before_index is None else min(before_index, len(df) - 1)
    start = max(PIVOT + 2, end - 12)

    for sweep_i in range(end - 1, start - 1, -1):
        prior_lows = [p for p in lows if p < sweep_i]
        prior_highs = [p for p in highs if p < sweep_i]

        if side == 1:
            if not prior_lows or not prior_highs:
                continue
            liquidity = float(low[prior_lows[-1]])
            trigger = float(high[prior_highs[-1]])
            swept = low[sweep_i] < liquidity and close[sweep_i] > liquidity
            if not swept:
                continue

            for confirm_i in range(sweep_i + 1, min(end, sweep_i + 7) + 1):
                if close[confirm_i] > trigger:
                    return {
                        "index": confirm_i,
                        "sweep_index": sweep_i,
                        "side": side,
                        "time": df.index[confirm_i].isoformat(),
                    }

        else:
            if not prior_highs or not prior_lows:
                continue
            liquidity = float(high[prior_highs[-1]])
            trigger = float(low[prior_lows[-1]])
            swept = high[sweep_i] > liquidity and close[sweep_i] < liquidity
            if not swept:
                continue

            for confirm_i in range(sweep_i + 1, min(end, sweep_i + 7) + 1):
                if close[confirm_i] < trigger:
                    return {
                        "index": confirm_i,
                        "sweep_index": sweep_i,
                        "side": side,
                        "time": df.index[confirm_i].isoformat(),
                    }

    return None


def _first_touch(df5, zone):
    """Return the first 5M candle that entered the POI after it formed."""
    start_time = pd.Timestamp(zone["time"])
    after = df5[df5.index > start_time]

    for i, (_, bar) in enumerate(after.iterrows()):
        touched = (
            float(bar["low"]) <= zone["top"]
            and float(bar["high"]) >= zone["bottom"]
        )
        if touched:
            return after.index[i], after.iloc[i]

    return None, None


def _make_signal(symbol, side, zone, entry, entry_type, df15, df5, inducement):
    """Create stop and two target levels from confirmed 15M liquidity."""
    a15 = float(atr(df15).iloc[-1])
    buffer = 0.1 * a15

    if side == 1:
        sl = zone["bottom"] - buffer
    else:
        sl = zone["top"] + buffer

    risk = abs(entry - sl)
    if not np.isfinite(risk) or risk <= 0:
        return None

    highs, lows = _confirmed_pivots(df15)
    levels = []

    if side == 1:
        levels = sorted(
            float(df15["high"].iloc[i])
            for i in highs
            if float(df15["high"].iloc[i]) > entry
        )
    else:
        levels = sorted(
            (
                float(df15["low"].iloc[i])
                for i in lows
                if float(df15["low"].iloc[i]) < entry
            ),
            reverse=True,
        )

    tp1 = levels[0] if levels else entry + side * risk
    tp2 = levels[1] if len(levels) > 1 else entry + side * 2 * risk

    if (tp1 - entry) * side <= 0:
        return None

    return {
        "instrument": symbol,
        "direction": "BUY" if side == 1 else "SELL",
        "side": side,
        "strategy": "KFX SMC",
        "strategy_key": "kfx_smc",
        "entry": float(entry),
        "entry_type": entry_type,
        "stop_loss": float(sl),
        "take_profit": [float(tp1), float(tp2)],
        "timestamp": df5.index[-1].isoformat(),
        "timeframe": "4H context / 15M structure / 5M entry",
        "exec_min": 5,
        "setup_min": 15,
        "dec": 3 if pip_size(symbol) in (0.01, 0.1) else 5,
        "confidence": 75 if len(zone["overlap"]) >= 2 else 65,
        "poi": zone,
        "inducement": inducement,
        "management": "After TP1, move SL to breakeven manually.",
    }


def evaluate_kfx(symbol, frames):
    """Evaluate the latest closed candles and return BUY / SELL / WAIT."""
    df4 = frames.get("4h")
    df15 = frames.get("15m")
    df5 = frames.get("5m")

    for tf, df in (("4h", df4), ("15m", df15), ("5m", df5)):
        if df is None or len(df) < MIN_BARS[tf]:
            return _empty("NO TRADE", f"Not enough {tf} candles")

    # 4H is context only; it does not veto an opposite 15M setup.
    context = "BULLISH" if df4["close"].iloc[-1] > df4["close"].iloc[-10] else "BEARISH"

    structure = _structure_break(df15)
    if not structure:
        return _empty(reason="Waiting for a confirmed 15M BOS or CHOCH")

    side = structure["side"]
    zones = _all_pois(df15, side)
    if not zones:
        return _empty(reason="No valid POI in the direction of the 15M structure break")

    # Test each POI from highest confluence to lowest.
    ranked = _rank_pois(zones, float(df5["close"].iloc[-1]))

    for _, _, _, zone, overlap in ranked:
        touch_time, touch_bar = _first_touch(df5, zone)
        if touch_time is None:
            continue

        touch_pos = df5.index.get_loc(touch_time)

        # PBID must be confirmed before the POI's first touch.
        pbid = _sweep_reclaim(df5.iloc[:touch_pos], side)
        leg_id = _sweep_reclaim(df15, side)

        # Leg ID must also precede the POI touch.
        touch15 = df15.index.searchsorted(touch_time, side="right") - 1
        if leg_id and leg_id["index"] >= touch15:
            leg_id = None

        if not pbid and not leg_id:
            # User rule: cancel on first touch if neither inducement exists.
            continue

        inducement = {
            "type": "PBID" if pbid else "LEG_ID",
            "time": (pbid or leg_id)["time"],
        }

        zone = dict(zone)
        zone["overlap"] = overlap
        midpoint = (zone["top"] + zone["bottom"]) / 2

        # Limit entry at POI midpoint.
        limit_signal = _make_signal(
            symbol, side, zone, midpoint, "limit", df15, df5, inducement
        )

        # Reaction entry: directional body >= 1 ATR and close beyond prior candle.
        last = df5.iloc[-1]
        prev = df5.iloc[-2]
        body = abs(float(last["close"]) - float(last["open"]))
        a5 = float(atr(df5).iloc[-1])

        if side == 1:
            reaction = (
                float(last["close"]) > float(last["open"])
                and float(last["close"]) > float(prev["high"])
                and body >= a5
            )
        else:
            reaction = (
                float(last["close"]) < float(last["open"])
                and float(last["close"]) < float(prev["low"])
                and body >= a5
            )

        reaction_signal = None
        if reaction:
            reaction_signal = _make_signal(
                symbol, side, zone, float(last["close"]), "market",
                df15, df5, inducement
            )

        signals = [s for s in (limit_signal, reaction_signal) if s]

        if signals:
            return {
                "state": "BUY" if side == 1 else "SELL",
                "reason": (
                    f"15M {structure['kind']} + {inducement['type']} + "
                    f"{len(overlap)} POI type(s)"
                ),
                "context_4h": context,
                "structure": structure,
                "signals": signals,
                "signal": signals[0],
            }

    return _empty(
        reason="No valid entry: POI touch without prior inducement, or no valid entry trigger"
    )
