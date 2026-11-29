
"""Live KFX SMC scanner with automatic signal outcome tracking."""
from __future__ import annotations

import json
import os
from collections import Counter

import pandas as pd

from . import DEFAULT_SYMBOLS
from .data import load_frames
from .kfx_strategy import evaluate_kfx
from .modes import MODES
from .news import fetch_news, upcoming_high
from .notify import send
from .tracker import (
    load_state,
    record_signal,
    save_state,
    update_open_signals,
)


BAR_MIN = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}

GRADE_RANK = {
    "A": 3,
    "B": 2,
    "C": 1,
    "D": 0,
}

MAX_SIGNAL_AGE_MINUTES = 10
FUTURE_CLOCK_TOLERANCE_MINUTES = 1


def closed_only(df, timeframe, now):
    """Remove a candle that has not fully closed."""
    if df is None or df.empty:
        return df

    if timeframe not in BAR_MIN:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    candle_close = (
        df.index[-1] + pd.Timedelta(minutes=BAR_MIN[timeframe])
    )

    if candle_close > now:
        return df.iloc[:-1]

    return df


def signal_freshness(signal, now):
    """Check signal age using the close time of its execution candle."""
    try:
        timestamp = pd.Timestamp(signal["timestamp"])
        execution_minutes = int(signal.get("exec_min", 5))

        if pd.isna(timestamp) or execution_minutes <= 0:
            return False, "invalid signal timestamp or execution timeframe"

        signal_close = (
            timestamp + pd.Timedelta(minutes=execution_minutes)
        )

        if signal_close.tzinfo is None:
            signal_close = signal_close.tz_localize("UTC")
        else:
            signal_close = signal_close.tz_convert("UTC")

        checked_at = now.tz_convert("UTC")

        age_minutes = (
            checked_at - signal_close
        ).total_seconds() / 60

    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return False, f"invalid signal time ({exc})"

    if age_minutes > MAX_SIGNAL_AGE_MINUTES:
        return False, f"stale signal ({age_minutes:.1f} minutes old)"

    if age_minutes < -FUTURE_CLOCK_TOLERANCE_MINUTES:
        return False, f"future-dated signal ({age_minutes:.1f} minutes)"

    return True, f"{age_minutes:.1f} minutes old"


def _record_kfx_signal(state, signal):
    """Record a KFX signal against its actual execution timeframe."""
    tp1, tp2 = signal["take_profit"]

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
        timestamp=pd.Timestamp(signal["timestamp"]).isoformat(),
        entry_type=signal.get("entry_type", "market"),
    )


def format_workflow(result):
    """Format a KFX signal using the existing Telegram alert formatter."""
    from .alerts import from_workflow

    return from_workflow(result)


def _diagnose_symbol(symbol, symbol_frames):
    """Print the available data and the strategy's exact rejection reason."""
    required = ("4h", "15m", "5m")

    counts = {
        tf: len(symbol_frames.get(tf, []))
        for tf in required
    }

    print(
        f"[diagnostic] {symbol}: "
        f"4H={counts['4h']} candles, "
        f"15M={counts['15m']} candles, "
        f"5M={counts['5m']} candles"
    )


def scan(
    symbols=None,
    modes=None,
    notify=True,
    min_grade="B",
    state_path=".state/seen.json",
    dry_run=False,
) -> list[dict]:
    """Scan KFX SMC setups and track their outcomes.

    Legacy strategies do not generate new alerts here.

    dry_run=True:
      - Does not send Telegram or Discord messages.
      - Does not record new signals.
      - Does not save tracker or seen-state changes.
    """
    symbols = symbols or DEFAULT_SYMBOLS
    modes = modes or list(MODES)

    seen = set()

    if os.path.exists(state_path):
        try:
            with open(state_path, encoding="utf-8") as f:
                saved_seen = json.load(f)

            if isinstance(saved_seen, list):
                seen = set(saved_seen)
            else:
                print(
                    "[scan] Seen-state file has an unexpected format; "
                    "starting with empty state."
                )

        except (OSError, ValueError):
            print(
                "[scan] Could not read seen-state file; "
                "starting with empty state."
            )

    tracker_state = load_state()

    need = {"4h", "15m", "5m"}

    for trade in tracker_state.get("signals", []):
        if trade.get("status") in ("OPEN", "PENDING"):
            timeframe = trade.get("timeframe")
            if timeframe in BAR_MIN:
                need.add(timeframe)

    print(
        f"[scan] Loading {len(symbols)} symbols "
        f"on timeframes: {', '.join(sorted(need))}"
    )
    print(f"[scan] Mode: {'DRY RUN' if dry_run else 'LIVE'}")

    frames_raw = load_frames(symbols, sorted(need))

    now = pd.Timestamp.now(tz="UTC")
    frames = {}

    for symbol in symbols:
        frames[symbol] = {}

        for timeframe, df in frames_raw.get(symbol, {}).items():
            if df is None or df.empty:
                print(
                    f"[diagnostic] {symbol}: no raw {timeframe} candles"
                )
                continue

            try:
                closed = closed_only(df, timeframe, now)
            except ValueError as exc:
                print(f"[scan] {symbol}: {exc}")
                continue

            if not closed.empty:
                frames[symbol][timeframe] = closed
            else:
                print(
                    f"[diagnostic] {symbol}: no closed {timeframe} candles"
                )

    tracker_changed = update_open_signals(tracker_state, frames)

    if tracker_changed:
        if dry_run:
            print(
                "[DRY RUN] Existing signal outcomes would be updated."
            )
        else:
            print(
                "[tracker] Updated outcomes for existing signals."
            )

    news = fetch_news()
    events = news.get("events", []) if news.get("ok") else []

    fresh = []
    rejection_counts = Counter()
    valid_count = 0
    error_count = 0
    duplicate_count = 0
    stale_count = 0

    print("\n========== KFX SMC DIAGNOSTICS ==========")

    for symbol in symbols:
        symbol_frames = frames.get(symbol, {})

        _diagnose_symbol(symbol, symbol_frames)

        try:
            result = evaluate_kfx(symbol, symbol_frames)

        except Exception as exc:
            error_count += 1
            rejection_counts["Strategy evaluation error"] += 1
            print(
                f"[diagnostic] {symbol}: ERROR — "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        signal = result.get("signal")
        reason = result.get("reason") or "No reason returned"
        context = result.get("context_4h") or "UNKNOWN"
        structure = result.get("structure")

        if not signal:
            rejection_counts[reason] += 1

            structure_text = (
                f"{structure.get('kind')} "
                f"at {structure.get('time')}"
                if structure
                else "None"
            )

            print(
                f"[diagnostic] {symbol}: WAIT | "
                f"4H context={context} | "
                f"15M structure={structure_text} | "
                f"Reason: {reason}"
            )
            continue

        valid_count += 1

        structure = structure or {}
        poi = signal.get("poi") or {}

        key = (
            f"{symbol}|kfx_smc|{signal['direction']}|"
            f"{structure.get('time', '')}|{poi.get('time', '')}"
        )

        if key in seen:
            duplicate_count += 1
            print(
                f"[diagnostic] {symbol}: valid setup, "
                "but already seen — duplicate skipped."
            )
            continue

        is_fresh, freshness_reason = signal_freshness(
            signal,
            pd.Timestamp.now(tz="UTC"),
        )

        if not is_fresh:
            stale_count += 1
            print(
                f"[diagnostic] {symbol}: signal rejected — "
                f"{freshness_reason}."
            )

            if not dry_run:
                seen.add(key)

            continue

        try:
            message = format_workflow({"signal": signal})

        except Exception as exc:
            error_count += 1
            print(
                f"[scan] {symbol}: alert formatting failed: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        warning = upcoming_high(events, symbol, now)
        if warning:
            message += "\n" + warning

        if dry_run:
            print(
                f"[DRY RUN] Valid {symbol} "
                f"{signal['direction']} KFX SMC signal "
                f"({signal.get('entry_type', 'market')})."
            )
            fresh.append(result)
            print("[DRY RUN] " + message)
            continue

        try:
            recorded = _record_kfx_signal(tracker_state, signal)

        except (KeyError, TypeError, ValueError) as exc:
            error_count += 1
            print(
                f"[tracker] {symbol}: could not record signal: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        if not recorded:
            duplicate_count += 1
            print(
                f"[tracker] {symbol}: duplicate KFX signal skipped."
            )
            seen.add(key)
            continue

        seen.add(key)
        fresh.append(result)

        print(
            f"[tracker] Recorded {symbol} "
            f"{signal['direction']} KFX SMC signal "
            f"({signal.get('entry_type', 'market')})."
        )

        if notify:
            try:
                send(message)
                print(f"[telegram] Alert send function called for {symbol}.")
            except Exception as exc:
                error_count += 1
                print(
                    f"[telegram] Send error for {symbol}: "
                    f"{type(exc).__name__}: {exc}"
                )
        else:
            print(message)

    print("\n========== KFX SCAN SUMMARY ==========")
    print(f"Symbols scanned: {len(symbols)}")
    print(f"Valid strategy signals: {valid_count}")
    print(f"New signals: {len(fresh)}")
    print(f"Duplicate signals: {duplicate_count}")
    print(f"Stale signals: {stale_count}")
    print(f"Errors: {error_count}")

    if rejection_counts:
        print("\nRejection reasons:")
        for reason, count in rejection_counts.most_common():
            print(f"  {count} symbols — {reason}")

    if dry_run:
        print(
            "\n[DRY RUN] Finished. No Telegram or Discord alerts were sent. "
            "No tracker or seen-state files were changed."
        )
    else:
        os.makedirs(
            os.path.dirname(state_path) or ".",
            exist_ok=True,
        )

        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(sorted(seen)[-500:], f, indent=2)

        save_state(tracker_state)

    if not fresh:
        print(
            f"\n[scan] {now:%Y-%m-%d %H:%M} UTC — "
            f"checked {len(symbols)} symbols, "
            "no new valid KFX SMC signals."
        )

    print(
        "[tracker] Total recorded signals: "
        f"{len(tracker_state.get('signals', []))}"
    )

    return fresh
