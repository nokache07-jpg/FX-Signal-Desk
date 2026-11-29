
"""KFX SMC entry model.

Closed-candle signal engine:
4H context -> 15M BOS/CHOCH and POIs -> 5M PBID / reaction entry.

This module generates alerts only. It does not place or modify broker orders.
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
PBID_LOOKBACK = 12
PBID_CONFIRM_BARS = 6
MIN_BARS = {"4h": 30, "15m": 60, "5m": 40}


def _empty(reason="No valid setup", context=None, structure=None):
    return {
        "state": "WAIT",
        "reason": reason,
        "context_4h": context,
        "structure": structure,
        "signals": [],
        "signal": None,
    }


def _confirmed_pivots(df, n=PIVOT, as_of=None):
    """Pivots knowable at as_of; no candle after as_of is used."""
    if df is None or len(df) < 2 * n + 1:
        return [], []

    end = len(df) - 1 if as_of is None else min(int(as_of), len(df) - 1)
    if end < 2 * n:
        return [], []

    # Calculate on the prefix available at that moment, not the full future frame.
    prefix = df.iloc[: end + 1]
    highs = pivot_idx(prefix["high"].to_numpy(), n, "max")
    lows = pivot_idx(prefix["low"].to_numpy(), n, "min")
    return highs, lows


def _trend_from_swings(df, highs, lows):
    if len(highs) < 2 or len(lows) < 2:
        return "NEUTRAL"

    hh = df["high"].iloc[highs[-1]] > df["high"].iloc[highs[-2]]
    hl = df["low"].iloc[lows[-1]] > df["low"].iloc[lows[-2]]
    lh = df["high"].iloc[highs[-1]] < df["high"].iloc[highs[-2]]
    ll = df["low"].iloc[lows[-1]] < df["low"].iloc[lows[-2]]

    if hh and hl:
        return "BULLISH"
    if lh and ll:
        return "BEARISH"
    return "NEUTRAL"


def _context_4h(df4):
    highs, lows = _confirmed_pivots(df4)
    return _trend_from_swings(df4, highs, lows)


def _structure_break(df):
    """Latest recent 15M close through a swing confirmed before that candle."""
    close = df["close"].to_numpy()
    last = len(df) - 1
    start = max(1, last - STRUCTURE_AGE + 1)
    events = []

    for i in range(start, last + 1):
        # A break candle cannot use a pivot that was confirmed on or after it.
        highs, lows = _confirmed_pivots(df, as_of=i - 1)
        prior_highs = [p for p in highs if p < i]
        prior_lows = [p for p in lows if p < i]

        if not prior_highs or not prior_lows:
            continue

        high_level = float(df["high"].iloc[prior_highs[-1]])
        low_level = float(df["low"].iloc[prior_lows[-1]])

        if close[i] > high_level and close[i - 1] <= high_level:
            events.append((i, 1, high_level, highs, lows))

        if close[i] < low_level and close[i - 1] >= low_level:
            events.append((i, -1, low_level, highs, lows))

    if not events:
        return None

    i, side, level, highs, lows = events[-1]
    trend = _trend_from_swings(df, highs, lows)
    kind = "CHOCH" if trend not in ("NEUTRAL", "BULLISH" if side == 1 else "BEARISH") else "BOS"

    return {
        "side": side,
        "index": i,
        "time": df.index[i].isoformat(),
        "level": level,
        "kind": kind,
    }


def _supply_demand(df):
    """Simple base-and-displacement supply/demand zones."""
    zones = []
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    a = atr(df).to_numpy(dtype=float)

    start = max(2, len(df) - POI_LOOKBACK)

    for base_i in range(start, len(df) - 1):
        impulse_i = base_i + 1
        ai = a[impulse_i]
        if not np.isfinite(ai) or ai <= 0:
            continue

        body = abs(c[impulse_i] - o[impulse_i])
        if body < 1.2 * ai:
            continue

        if c[base_i] < o[base_i] and c[impulse_i] > h[base_i]:
            side = 1
        elif c[base_i] > o[base_i] and c[impulse_i] < l[base_i]:
            side = -1
        else:
            continue

        bottom, top = float(l[base_i]), float(h[base_i])
        later = c[impulse_i + 1:]

        if side == 1 and len(later) and np.any(later < bottom):
            continue
        if side == -1 and len(later) and np.any(later > top):
            continue

        zones.append({
            "kind": "SD",
            "side": side,
            "bottom": bottom,
            "top": top,
            # The zone is only knowable after the displacement candle closes.
            "index": impulse_i,
            "time": df.index[impulse_i].isoformat(),
        })

    return zones


def _index_at_time(df, value):
    ts = pd.Timestamp(value)
    loc = df.index.get_indexer([ts])[0]
    if loc >= 0:
        return int(loc)
    return max(0, min(len(df) - 1, int(df.index.searchsorted(ts, side="right") - 1)))


def _all_pois(df15, side, structure_index):
    """Return valid OB, FVG and SD zones formed in the post-break leg."""
    found = []

    for z in find_fvgs(df15, keep=30):
        if z["side"] != side:
            continue
        # zones.py timestamps an FVG at candle 1; candle 3 confirms its formation.
        formed_i = _index_at_time(df15, z["t0"]) + 2
        found.append({
            "kind": "FVG",
            "side": side,
            "bottom": float(z["bottom"]),
            "top": float(z["top"]),
            "index": formed_i,
            "time": df15.index[formed_i].isoformat(),
            "status": z.get("status", "fresh"),
        })

    for z in find_obs(df15, keep=30):
        if z["side"] != side:
            continue
        # zones.py timestamps an OB at its base candle; displacement confirms it next.
        formed_i = _index_at_time(df15, z["t0"]) + 1
        found.append({
            "kind": "OB",
            "side": side,
            "bottom": float(z["bottom"]),
            "top": float(z["top"]),
            "index": formed_i,
            "time": df15.index[formed_i].isoformat(),
            "status": z.get("status", "fresh"),
        })

    found.extend(z for z in _supply_demand(df15) if z["side"] == side)

    close = df15["close"].to_numpy(dtype=float)
    valid = []

    for z in found:
        if z["index"] >= len(df15) or z["index"] < structure_index:
            continue

        # A close through the far edge invalidates the POI.
        later = close[z["index"] + 1:]
        if side == 1 and len(later) and np.any(later < z["bottom"]):
            continue
        if side == -1 and len(later) and np.any(later > z["top"]):
            continue

        z["available_time"] = (
            df15.index[z["index"]] + pd.Timedelta(minutes=15)
        ).isoformat()
        valid.append(z)

    return valid


def _rank_pois(zones, price):
    """Prefer overlapping POI families, then fresher zones and nearer prices."""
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

        midpoint = (z["top"] + z["bottom"]) / 2
        ranked.append((
            -len(overlaps),
            -z["index"],
            abs(midpoint - price),
            z,
            sorted(overlaps),
        ))

    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return ranked


def _sweep_reclaim(df, side, before_index=None):
    """Sweep a confirmed internal pivot, then close through opposing structure.

    before_index is exclusive, so an event on the POI's first-touch candle
    cannot count as inducement that happened beforehand.
    """
    end = len(df) - 1 if before_index is None else min(
        int(before_index) - 1, len(df) - 1
    )
    start = max(2 * PIVOT + 2, end - PBID_LOOKBACK)
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    events = []

    for sweep_i in range(end - 1, start - 1, -1):
        highs, lows = _confirmed_pivots(df, as_of=sweep_i - 1)
        prior_highs = [p for p in highs if p < sweep_i]
        prior_lows = [p for p in lows if p < sweep_i]

        if not prior_highs or not prior_lows:
            continue

        if side == 1:
            liquidity = float(low[prior_lows[-1]])
            trigger = float(high[prior_highs[-1]])
            swept = low[sweep_i] < liquidity and close[sweep_i] > liquidity
            if not swept:
                continue
            for confirm_i in range(
                sweep_i + 1,
                min(end, sweep_i + PBID_CONFIRM_BARS) + 1
            ):
                if close[confirm_i] > trigger:
                    events.append(confirm_i)
                    break

        else:
            liquidity = float(high[prior_highs[-1]])
            trigger = float(low[prior_lows[-1]])
            swept = high[sweep_i] > liquidity and close[sweep_i] < liquidity
            if not swept:
                continue
            for confirm_i in range(
                sweep_i + 1,
                min(end, sweep_i + PBID_CONFIRM_BARS) + 1
            ):
                if close[confirm_i] < trigger:
                    events.append(confirm_i)
                    break

    if not events:
        return None

    confirm_i = max(events)
    return {
        "index": confirm_i,
        "sweep_index": None,
        "side": side,
        "time": df.index[confirm_i].isoformat(),
    }


def _first_touch(df5, zone):
    """Find the first 5M candle to enter a POI after it became knowable."""
    available = pd.Timestamp(zone["available_time"])
    start = int(df5.index.searchsorted(available, side="left"))

    for pos in range(start, len(df5)):
        bar = df5.iloc[pos]
        touched = (
            float(bar["low"]) <= zone["top"]
            and float(bar["high"]) >= zone["bottom"]
        )
        if touched:
            return {"index": pos, "time": df5.index[pos].isoformat()}

    return None


def _event_after_zone(event, df, minutes, available_time):
    if not event:
        return False
    confirmed_at = (
        df.index[event["index"]] + pd.Timedelta(minutes=minutes)
    )
    return confirmed_at >= pd.Timestamp(available_time)


def _reaction_confirmed(df5, side):
    if len(df5) < 2:
        return False

    last = df5.iloc[-1]
    prev = df5.iloc[-2]
    body = abs(float(last["close"]) - float(last["open"]))
    a5 = float(atr(df5).iloc[-1])

    if not np.isfinite(a5) or a5 <= 0:
        return False

    if side == 1:
        return (
            float(last["close"]) > float(last["open"])
            and float(last["close"]) > float(prev["high"])
            and body >= a5
        )

    return (
        float(last["close"]) < float(last["open"])
        and float(last["close"]) < float(prev["low"])
        and body >= a5
    )


def _price_decimals(symbol):
    s = symbol.upper().replace("/", "")
    if "JPY" in s:
        return 3
    if s.startswith("XAU") or s in ("USOIL", "WTI", "WTIUSD", "XTIUSD"):
        return 2
    if s.startswith("XAG"):
        return 3
    return 5


def _make_signal(symbol, side, zone, entry, entry_type, df15, df5, inducement):
    a15 = float(atr(df15).iloc[-1])
    if not np.isfinite(a15) or a15 <= 0:
        return None

    buffer = 0.1 * a15
    sl = zone["bottom"] - buffer if side == 1 else zone["top"] + buffer
    risk = abs(entry - sl)

    if not np.isfinite(risk) or risk <= 0:
        return None

    highs, lows = _confirmed_pivots(df15)
    current = float(df5["close"].iloc[-1])

    if side == 1:
        targets = sorted(
            float(df15["high"].iloc[i])
            for i in highs
            if float(df15["high"].iloc[i]) > max(entry, current)
        )
    else:
        targets = sorted(
            (
                float(df15["low"].iloc[i])
                for i in lows
                if float(df15["low"].iloc[i]) < min(entry, current)
            ),
            reverse=True,
        )

    tp1 = targets[0] if targets else entry + side * risk
    tp2 = targets[1] if len(targets) > 1 else entry + side * 2 * risk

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
        "setup_min": 5,
        "expiry": 6,
        "dec": _price_decimals(symbol),
        "confidence": 75 if len(zone["overlap"]) >= 2 else 65,
        "poi": zone,
        "inducement": inducement,
        "management": "After TP1, move SL to breakeven manually.",
    }


def evaluate_kfx(symbol, frames):
    """Evaluate latest closed candles and return one BUY / SELL setup or WAIT."""
    df4 = frames.get("4h")
    df15 = frames.get("15m")
    df5 = frames.get("5m")

    for tf, df in (("4h", df4), ("15m", df15), ("5m", df5)):
        if df is None or len(df) < MIN_BARS[tf]:
            return _empty(f"Not enough {tf} candles")

    # 4H is descriptive context only; it never blocks a valid 15M reversal.
    context = _context_4h(df4)
    structure = _structure_break(df15)

    if not structure:
        return _empty(
            "Waiting for a recent, confirmed 15M BOS or CHOCH",
            context=context,
        )

    side = structure["side"]
    zones = _all_pois(df15, side, structure["index"])

    if not zones:
        return _empty(
            "No valid OB, FVG or supply/demand POI formed in the 15M leg",
            context=context,
            structure=structure,
        )

    ranked = _rank_pois(zones, float(df5["close"].iloc[-1]))

    for _, _, _, original_zone, overlap in ranked:
        zone = dict(original_zone)
        zone["overlap"] = overlap

        touch = _first_touch(df5, zone)
        available = zone["available_time"]

        if touch:
            touch_pos = touch["index"]
            touch_time = pd.Timestamp(touch["time"])
            touch15 = int(df15.index.searchsorted(touch_time, side="right") - 1)

            # Only inducement confirmed before the first-touch candle counts.
            pbid = _sweep_reclaim(df5, side, before_index=touch_pos)
            leg_id = _sweep_reclaim(df15, side, before_index=touch15)

            if not _event_after_zone(pbid, df5, 5, available):
                pbid = None
            if not _event_after_zone(leg_id, df15, 15, available):
                leg_id = None

            if not pbid and not leg_id:
                # First touch without prior inducement permanently cancels this POI.
                continue

            # PBID is primary; Leg ID is the fallback.
            chosen = pbid or leg_id
            inducement = {
                "type": "PBID" if pbid else "LEG_ID",
                "time": chosen["time"],
            }

            # A reaction entry is valid only close to the first touch.
            bars_since_touch = len(df5) - 1 - touch_pos
            if bars_since_touch > 1 or not _reaction_confirmed(df5, side):
                continue

            entry = float(df5["close"].iloc[-1])
            signal = _make_signal(
                symbol, side, zone, entry, "market", df15, df5, inducement
            )

        else:
            # No first touch yet: an inducement must be recent and post-POI.
            pbid = _sweep_reclaim(df5, side)
            leg_id = _sweep_reclaim(df15, side)

            if not _event_after_zone(pbid, df5, 5, available):
                pbid = None
            if not _event_after_zone(leg_id, df15, 15, available):
                leg_id = None

            pbid_recent = (
                pbid is not None
                and len(df5) - 1 - pbid["index"] <= 1
            )
            leg_recent = (
                leg_id is not None
                and len(df15) - 1 - leg_id["index"] <= 1
            )

            # PBID takes priority; use Leg ID only when no recent PBID exists.
            if pbid_recent:
                chosen = pbid
                inducement_type = "PBID"
            elif leg_recent:
                chosen = leg_id
                inducement_type = "LEG_ID"
            else:
                continue

            current = float(df5["close"].iloc[-1])
            midpoint = (zone["top"] + zone["bottom"]) / 2

            # A pending limit must still be on the correct side of current price.
            if side == 1 and current <= zone["top"]:
                continue
            if side == -1 and current >= zone["bottom"]:
                continue

            inducement = {
                "type": inducement_type,
                "time": chosen["time"],
            }
            signal = _make_signal(
                symbol, side, zone, midpoint, "limit", df15, df5, inducement
            )

        if signal:
            return {
                "state": "BUY" if side == 1 else "SELL",
                "reason": (
                    f"15M {structure['kind']} + {inducement['type']} + "
                    f"{len(overlap)} overlapping POI type(s)"
                ),
                "context_4h": context,
                "structure": structure,
                "signals": [signal],
                "signal": signal,
            }

    return _empty(
        "No valid entry: inducement was missing, the POI was already consumed, "
        "or the required entry trigger did not occur",
        context=context,
        structure=structure,
)
