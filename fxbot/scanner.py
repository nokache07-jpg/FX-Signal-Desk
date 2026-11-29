
"""Live KFX SMC scanner with automatic signal outcome tracking."""
from __future__ import annotations

import json
import os

import pandas as pd

from . import DEFAULT_SYMBOLS
from .config import load as load_config
from .data import load_frames
from .kfx_strategy import evaluate_kfx
from .modes import MODES
from .news import fetch_news, upcoming_high
from .notify import send
from .tracker import load_state, record_signal, save_state, update_open_signals


BAR_MIN = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "1d": 1440,
}


def closed_only(df: pd.DataFrame, iv: str, now: pd.Timestamp) -> pd.DataFrame:
    """Drop a still-forming candle."""
    if df.empty:
        return df
    if df.index[-1] + pd.Timedelta(minutes=BAR_MIN[iv]) > now:
        return df.iloc[:-1]
    return df


def _record_kfx_signal(state: dict, signal: dict) -> bool:
    """Record a KFX signal on its actual 5-minute execution timeframe."""
    tp1, tp2 = signal["take_profit"]
    candle_close = (
        pd.Timestamp(signal["timestamp"])
        + pd.Timedelta(minutes=signal.get("exec_min", 5))
    )

    return record_signal(
        state,
        symbol=signal["instrument"],
        side=signal["direction"],
        strategy=signal["strategy"],
        timeframe="5m",
        entry=signal["entry"],
        sl=signal["stop_loss"],
        tp1=tp1,
        tp2=tp2,
        timestamp=candle_close.isoformat(),
        entry_type=signal.get("entry_type", "market"),
    )


def format_workflow(result: dict) -> str:
    """Use the existing Telegram card formatter for a KFX signal."""
    from .alerts import from_workflow
    return from_workflow(result)


def scan(
    symbols=None,
    modes=None,
    notify=True,
    min_grade="B",
    state_path=".state/seen.json",
) -> list[dict]:
    """Scan only KFX SMC for new alerts.

    modes and min_grade remain in the signature for CLI compatibility.
    They no longer activate the retired legacy signal strategies.
    """
    symbols = symbols or DEFAULT_SYMBOLS
    modes = modes or list(MODES)

    seen = set()
    if os.path.exists(state_path):
        try:
            with open(state_path, encoding="utf-8") as f:
                seen = set(json.load(f))
        except (OSError, ValueError):
            print("[scan] Could not read seen-state file; starting with an empty set.")

    now = pd.Timestamp.now(tz="UTC")
    fresh = []

    cfg = load_config()
    tracker_state = load_state()

    # KFX always needs these three timeframes.
    need = {"4h", "15m", "5m"}

    # Preserve outcome tracking for older signals already in the tracker.
    for trade in tracker_state.get("signals", []):
        if trade.get("status") in ("OPEN", "PENDING"):
            tf = trade.get("timeframe")
            if tf in BAR_MIN:
                need.add(tf)

    frames_raw = load_frames(symbols, sorted(need))

    # Work only with completed candles. The tracker must not score live candles.
    frames = {}
    for sym in symbols:
        frames[sym] = {}
        for tf, df in frames_raw.get(sym, {}).items():
            if df is None or df.empty:
                continue
            closed = closed_only(df, tf, now)
            if not closed.empty:
                frames[sym][tf] = closed

    # Update old and new open trades before evaluating fresh setups.
    if update_open_signals(tracker_state, frames):
        print("[tracker] Updated outcomes for existing signals.")

    news = fetch_news()
    events = news["events"] if news.get("ok") else []

    for sym in symbols:
        symbol_frames = frames.get(sym, {})

        try:
            result = evaluate_kfx(sym, symbol_frames)
        except Exception as exc:
            print(f"[scan] {sym} KFX SMC error: {type(exc).__name__}: {exc}")
            continue

        signal = result.get("signal")
        if not signal:
            continue

        structure = result.get("structure") or {}
        poi = signal.get("poi") or {}

        # One alert per symbol + direction + structure break + POI.
        # This prevents repeated alerts every five minutes for the same setup.
        key = (
            f"{sym}|kfx_smc|{signal['direction']}|"
            f"{structure.get('time', '')}|{poi.get('time', '')}"
        )

        if key in seen:
            continue

        seen.add(key)

        # Do not send a duplicate if this exact signal is already in tracker history.
        recorded = _record_kfx_signal(tracker_state, signal)
        if not recorded:
            print(f"[tracker] {sym} duplicate KFX signal skipped.")
            continue

        fresh.append(result)
        print(
            f"[tracker] Recorded {sym} {signal['direction']} "
            f"KFX SMC signal ({signal['entry_type']})."
        )

        message = format_workflow({"signal": signal})
        warning = upcoming_high(events, sym, now)
        if warning:
            message += "\n" + warning

        (send if notify else print)(message)

    # Persist deduplication and trade tracking as before.
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(sorted(seen)[-500:], f)

    save_state(tracker_state)

    if not fresh:
        print(
            f"[scan] {now:%Y-%m-%d %H:%M} UTC - "
            f"checked {len(symbols)} pairs, no new KFX SMC setups"
        )

    print(
        f"[tracker] Total recorded signals: "
        f"{len(tracker_state.get('signals', []))}"
    )

    return fresh
