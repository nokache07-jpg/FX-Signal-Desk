
"""Live KFX SMC scanner with automatic signal outcome tracking."""
from __future__ import annotations

import json
import os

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

# Required by the existing trading CLI.
GRADE_RANK = {
    "A": 3,
    "B": 2,
    "C": 1,
    "D": 0,
}

MAX_SIGNAL_AGE_MINUTES = 10
FUTURE_CLOCK_TOLERANCE_MINUTES = 1


def closed_only(
    df: pd.DataFrame,
    timeframe: str,
    now: pd.Timestamp,
) -> pd.DataFrame:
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


def signal_freshness(
    signal: dict,
    now: pd.Timestamp,
) -> tuple[bool, str]:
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


def _record_kfx_signal(
    state: dict,
    signal: dict,
) -> bool:
    """Record a KFX signal against its actual execution timeframe.

    Candle timestamps represent candle opening times. Keeping the original
    timestamp ensures the tracker checks the next candle after the signal
    candle, rather than accidentally skipping that first subsequent candle.
    """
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


def format_workflow(result: dict) -> str:
    """Format a KFX signal using the existing Telegram alert formatter."""
    from .alerts import from_workflow

    return from_workflow(result)


def scan(
    symbols=None,
    modes=None,
    notify=True,
    min_grade="B",
    state_path=".state/seen.json",
    dry_run=False,
) -> list[dict]:
    """Scan KFX SMC setups and track their outcomes.

    modes and min_grade remain available for CLI compatibility.
    Legacy strategies do not generate new trading alerts here.

    dry_run=True:
      - Does not send Telegram or Discord messages.
      - Does not record new signals.
      - Does not save tracker or seen-state changes.
    """
    symbols = symbols or DEFAULT_SYMBOLS
    modes = modes or list(MODES)

    seen = set()

    # Load previously seen signal identifiers.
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

    # Load the existing tracker database.
    tracker_state = load_state()

    # KFX strategy requires these three timeframes.
    need = {"4h", "15m", "5m"}

    # Include timeframes needed to monitor older recorded trades.
    for trade in tracker_state.get("signals", []):
        if trade.get("status") in ("OPEN", "PENDING"):
            timeframe = trade.get("timeframe")

            if timeframe in BAR_MIN:
                need.add(timeframe)

    print(
        f"[scan] Loading {len(symbols)} symbols "
        f"on timeframes: {', '.join(sorted(need))}"
    )

    # Download market data.
    frames_raw = load_frames(
        symbols,
        sorted(need),
    )

    # Use current time after data loading.
    now = pd.Timestamp.now(tz="UTC")

    # Keep completed candles only.
    frames = {}

    for symbol in symbols:
        frames[symbol] = {}

        for timeframe, df in frames_raw.get(symbol, {}).items():
            if df is None or df.empty:
                continue

            try:
                closed = closed_only(
                    df,
                    timeframe,
                    now,
                )
            except ValueError as exc:
                print(f"[scan] {symbol}: {exc}")
                continue

            if not closed.empty:
                frames[symbol][timeframe] = closed

    # Update previously recorded outcomes in memory.
    # In dry-run mode these changes are deliberately not saved.
    tracker_changed = update_open_signals(
        tracker_state,
        frames,
    )

    if tracker_changed:
        if dry_run:
            print(
                "[DRY RUN] Existing signal outcomes would be updated."
            )
        else:
            print(
                "[tracker] Updated outcomes for existing signals."
            )

    # Fetch the economic calendar once per scan.
    news = fetch_news()

    events = (
        news.get("events", [])
        if news.get("ok")
        else []
    )

    fresh = []

    # Evaluate each symbol with the KFX strategy.
    for symbol in symbols:
        symbol_frames = frames.get(symbol, {})

        try:
            result = evaluate_kfx(
                symbol,
                symbol_frames,
            )

        except Exception as exc:
            print(
                f"[scan] {symbol} KFX SMC error: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        signal = result.get("signal")

        if not signal:
            continue

        structure = result.get("structure") or {}
        poi = signal.get("poi") or {}

        # Identify a unique setup from its structure break and POI.
        key = (
            f"{symbol}|kfx_smc|{signal['direction']}|"
            f"{structure.get('time', '')}|{poi.get('time', '')}"
        )

        if key in seen:
            continue

        # Reject stale or future-dated signals.
        is_fresh, freshness_reason = signal_freshness(
            signal,
            pd.Timestamp.now(tz="UTC"),
        )

        if not is_fresh:
            print(
                f"[scan] {symbol}: signal rejected — "
                f"{freshness_reason}."
            )

            # In normal mode, remember expired setups to avoid
            # reconsidering the same expired setup every five minutes.
            if not dry_run:
                seen.add(key)

            continue

        # Format before recording, so a formatting failure cannot
        # leave a saved trade with no corresponding alert.
        try:
            message = format_workflow(
                {"signal": signal}
            )

        except Exception as exc:
            print(
                f"[scan] {symbol}: alert formatting failed: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        # Add a high-impact economic news warning if appropriate.
        warning = upcoming_high(
            events,
            symbol,
            now,
        )

        if warning:
            message += "\n" + warning

        # Dry-run never records a new signal.
        if dry_run:
            print(
                f"[DRY RUN] Valid {symbol} "
                f"{signal['direction']} KFX SMC signal "
                f"({signal.get('entry_type', 'market')})."
            )

            fresh.append(result)

            print("[DRY RUN] " + message)
            continue

        # Record the signal before sending the alert.
        try:
            recorded = _record_kfx_signal(
                tracker_state,
                signal,
            )

        except (KeyError, TypeError, ValueError) as exc:
            print(
                f"[tracker] {symbol}: could not record signal: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        if not recorded:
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

        # Send the alert or print it when notifications are disabled.
        if notify:
            send(message)
        else:
            print(message)

    # Never write tracker or seen-state files during a dry run.
    if dry_run:
        print(
            "[DRY RUN] Finished. No Telegram or Discord alerts were sent. "
            "No tracker or seen-state files were changed."
        )

    else:
        os.makedirs(
            os.path.dirname(state_path) or ".",
            exist_ok=True,
        )

        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(
                sorted(seen)[-500:],
                f,
                indent=2,
            )

        save_state(tracker_state)

    if not fresh:
        print(
            f"[scan] {now:%Y-%m-%d %H:%M} UTC — "
            f"checked {len(symbols)} symbols, "
            "no new valid KFX SMC signals."
        )

    print(
        "[tracker] Total recorded signals: "
        f"{len(tracker_state.get('signals', []))}"
    )

    return fresh
