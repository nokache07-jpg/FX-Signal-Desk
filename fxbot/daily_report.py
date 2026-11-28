"""Send the daily signal-performance report to Telegram."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from .tracker import daily_report, load_state, _as_utc

EAT = ZoneInfo("Africa/Addis_Ababa")


def _send_telegram(message: str) -> None:
    """Send to every configured chat and fail the workflow if any send fails."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    raw_chats = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    chats = [item.strip() for item in raw_chats.replace(";", ",").split(",") if item.strip()]

    if not token:
        raise RuntimeError("Missing GitHub Actions secret: TELEGRAM_BOT_TOKEN")
    if not chats:
        raise RuntimeError("Missing GitHub Actions secret: TELEGRAM_CHAT_ID")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chat_id in chats:
        payload = json.dumps({"chat_id": chat_id, "text": message}).encode("utf-8")
        request = Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=25) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise RuntimeError(f"Telegram returned HTTP {exc.code} while sending the report.") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Could not reach Telegram: {type(exc).__name__}.") from None
        except json.JSONDecodeError:
            raise RuntimeError("Telegram returned an unreadable response.") from None

        if not isinstance(result, dict) or not result.get("ok"):
            detail = result.get("description", "unknown Telegram API error") if isinstance(result, dict) else "invalid Telegram response"
            raise RuntimeError(f"Telegram rejected the report: {detail}")


def _created_on_eat_day(signal: dict, day_text: str) -> bool:
    """Match the tracker report's signal-creation-day rule."""
    try:
        return _as_utc(signal["signal_time"]).astimezone(EAT).date().isoformat() == day_text
    except (KeyError, TypeError, ValueError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Send one KFX daily report to Telegram.")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--date", dest="report_date", help="Ethiopia date to report (YYYY-MM-DD).")
    choices.add_argument("--yesterday", action="store_true", help="Report the previous Ethiopia calendar day.")
    args = parser.parse_args()

    try:
        today = datetime.now(EAT).date()
        if args.report_date:
            try:
                report_day = date.fromisoformat(args.report_date)
            except ValueError:
                raise RuntimeError("Report date must use YYYY-MM-DD format.") from None
        elif args.yesterday:
            report_day = today - timedelta(days=1)
        else:
            report_day = today

        day_text = report_day.isoformat()
        state = load_state()
        message = daily_report(state, day=day_text)

        # Zero closed trades is not a 0% result; there is no win-rate sample yet.
        wins = sum(
            item.get("status") == "WIN"
            for item in state.get("signals", [])
            if _created_on_eat_day(item, day_text)
        )
        losses = sum(
            item.get("status") == "LOSS"
            for item in state.get("signals", [])
            if _created_on_eat_day(item, day_text)
        )
        if wins + losses == 0:
            message = message.replace(
                "Win rate of closed signals: 0.0%",
                "Win rate of closed signals: N/A (no closed signals yet)",
            )

        _send_telegram(message)
        print(f"[daily-report] Successfully sent Telegram report for {day_text} (EAT).")
        return 0
    except RuntimeError as exc:
        print(f"[daily-report] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
