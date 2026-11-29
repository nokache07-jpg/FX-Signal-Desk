  
from __future__ import annotations

import argparse
import os

from . import DEFAULT_SYMBOLS
from .backtest import format_report, run_backtest, split_backtest
from .config import load as load_config, spread_pips
from .data import fetch, load_csv, resample, synthetic
from .modes import MODES
from .strategies import STRATEGIES

MODE_CHOICES = ["both", *MODES]


def _combos(strategy: str, mode: str):
    """Return strategy/mode combinations that are supported."""
    names = list(STRATEGIES) if strategy == "all" else [strategy]
    modes = list(MODES) if mode == "both" else [mode]

    return [
        (name, selected_mode)
        for name in names
        for selected_mode in modes
        if selected_mode in STRATEGIES[name].PRESETS
    ]


def _synthetic_for(interval: str):
    return synthetic(
        interval,
        days=900 if interval == "1d" else 300,
    )


def cmd_backtest(args):
    os.makedirs("reports", exist_ok=True)
    summary = []

    for symbol in args.symbol:
        for name, mode in _combos(args.strategy, args.mode):
            strategy = STRATEGIES[name](mode)
            interval = strategy.preset["interval"]

            if args.synthetic:
                df = _synthetic_for(interval)
            elif args.csv:
                df = load_csv(args.csv, interval)
            else:
                df = fetch(symbol, interval)

            cfg = load_config()

            spread = (
                args.spread
                if args.spread is not None
                else spread_pips(cfg, symbol)
            )

            kwargs = {
                "risk_pct": args.risk,
                "spread_pips": spread,
                "slippage_pips": cfg["backtest"]["slippage_pips"],
                "commission_pips": cfg["backtest"]["commission_pips"],
            }

            signals = strategy.generate(df, symbol)

            if args.split:
                development, evaluation, cutoff = split_backtest(
                    df,
                    signals,
                    symbol,
                    args.split,
                    **kwargs,
                )

                print(
                    format_report(
                        development,
                        f"{symbol} {name}/{mode} DEVELOPMENT "
                        f"(before {cutoff:%Y-%m-%d})",
                    ),
                    "\n",
                )

                print(
                    format_report(
                        evaluation,
                        f"{symbol} {name}/{mode} EVALUATION "
                        f"(from {cutoff:%Y-%m-%d}, never tuned on)",
                    ),
                    "\n",
                )

                summary.append(
                    (f"{symbol} {name}/{mode} evaluation", evaluation.stats)
                )
                continue

            result = run_backtest(
                df,
                signals,
                symbol,
                **kwargs,
            )

            title = (
                f"{symbol} {name}/{mode} "
                f"({interval}, {len(df)} bars)"
            )

            print(format_report(result, title), "\n")
            summary.append((title, result.stats))

            if not args.no_chart and result.stats.get("trades", 0):
                try:
                    from .charts import make_chart

                    path = f"reports/{symbol}_{name}_{mode}.html"

                    make_chart(
                        df,
                        result.trades,
                        title,
                        path,
                    )

                    print(f"  chart -> {path}\n")

                except ImportError:
                    print("  (pip install plotly for charts)")

    print("SUMMARY")

    for title, stats in summary:
        print(
            f"  {title:<52} "
            f"trades={stats.get('trades')}  "
            f"WR={stats.get('win_rate')}%  "
            f"avgR={stats.get('avg_R')}  "
            f"PF={stats.get('profit_factor')}  "
            f"DD={stats.get('max_drawdown_pct')}%"
        )


def pd_time(timestamp: int) -> str:
    import pandas as pd

    return (
        pd.Timestamp(timestamp, unit="s", tz="UTC")
        .tz_convert("Asia/Kolkata")
        .strftime("%a %d %b %H:%M")
    )


def main():
    parser = argparse.ArgumentParser(prog="fxbot")
    sub = parser.add_subparsers(
        dest="cmd",
        required=True,
    )

    def bt_args(command_parser):
        command_parser.add_argument(
            "--symbol",
            nargs="+",
            default=["EURUSD"],
        )
        command_parser.add_argument(
            "--strategy",
            default="all",
            choices=["all", *STRATEGIES],
        )
        command_parser.add_argument(
            "--mode",
            default="both",
            choices=MODE_CHOICES,
        )
        command_parser.add_argument("--csv")
        command_parser.add_argument(
            "--synthetic",
            action="store_true",
        )
        command_parser.add_argument(
            "--risk",
            type=float,
            default=1.0,
            help="% equity risked per trade",
        )
        command_parser.add_argument(
            "--spread",
            type=float,
            default=None,
            help="Spread in pips (default: typical for the pair, see config)",
        )
        command_parser.add_argument(
            "--split",
            type=float,
            default=0.0,
            help=(
                "Example: 0.7 reports the first 70%% as development "
                "and the final 30%% as evaluation."
            ),
        )
        command_parser.add_argument(
            "--no-chart",
            action="store_true",
        )

    bt_args(sub.add_parser("backtest"))

    bt_args(
        sub.add_parser(
            "demo",
            help="Offline run on synthetic data",
        )
    )

    # Scanner command.
    scanner_parser = sub.add_parser(
        "scan",
        help="Look for live KFX SMC setups and alert",
    )

    scanner_parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_SYMBOLS,
    )
    scanner_parser.add_argument(
        "--mode",
        default="both",
        choices=MODE_CHOICES,
    )
    scanner_parser.add_argument(
        "--no-notify",
        action="store_true",
        help="Print alerts instead of sending notifications",
    )
    scanner_parser.add_argument(
        "--min-grade",
        default="B",
        choices=["A", "B", "C"],
        help="Lowest grade worth an alert (retained for compatibility)",
    )
    scanner_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Scan without sending Telegram/Discord alerts "
            "or changing saved tracker state"
        ),
    )

    # Analysis command.
    analysis_parser = sub.add_parser(
        "analyze",
        help="Full analysis and signal for one pair",
    )
    analysis_parser.add_argument(
        "--symbol",
        default="EURUSD",
    )
    analysis_parser.add_argument(
        "--mode",
        default="scalp",
        choices=list(MODES),
    )
    analysis_parser.add_argument(
        "--synthetic",
        action="store_true",
    )

    # Validation command.
    validation_parser = sub.add_parser(
        "validate",
        help="Replay the existing live signal logic over history",
    )
    validation_parser.add_argument(
        "--symbol",
        default="EURUSD",
    )
    validation_parser.add_argument(
        "--mode",
        default="swing",
        choices=list(MODES),
    )
    validation_parser.add_argument(
        "--csv",
        help="15m or finer OHLC CSV in UTC",
    )
    validation_parser.add_argument(
        "--synthetic",
        action="store_true",
    )
    validation_parser.add_argument(
        "--step",
        type=int,
        default=3,
        help="Bars between checks (keep <=3 for scalp)",
    )
    validation_parser.add_argument(
        "--spread",
        type=float,
        default=None,
        help="Spread in pips (default: typical for the pair)",
    )
    validation_parser.add_argument(
        "--min-ratio",
        type=float,
        default=0.6,
        help="Share of confirmations required",
    )

    # Dashboard command.
    dashboard_parser = sub.add_parser(
        "dashboard",
        help="Build the web dashboard",
    )
    dashboard_parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_SYMBOLS,
    )
    dashboard_parser.add_argument(
        "--out",
        default="docs",
        help="Output folder (index.html and data files)",
    )
    dashboard_parser.add_argument(
        "--demo",
        action="store_true",
        help="Use made-up prices, labelled as demo",
    )

    # News command.
    news_parser = sub.add_parser(
        "news",
        help="News trading playbook (information only)",
    )
    news_parser.add_argument(
        "--demo",
        action="store_true",
        help="Use made-up sample events",
    )
    news_parser.add_argument(
        "--symbols",
        nargs="*",
        default=None,
    )
    news_parser.add_argument(
        "--hours",
        type=int,
        default=96,
    )
    news_parser.add_argument(
        "--currency",
        help="Only events for one currency, e.g. USD",
    )
    news_parser.add_argument(
        "--event",
        help="Part of an event title, used with --actual",
    )
    news_parser.add_argument(
        "--actual",
        help="Actual released number, e.g. 210K",
    )

    sub.add_parser(
        "strategies",
        help="List every strategy and its supported views",
    )

    # Existing workflow command.
    workflow_parser = sub.add_parser(
        "workflow",
        help="Run the 1h plan -> 15m setup -> 5m execution check",
    )
    workflow_parser.add_argument(
        "--symbol",
        default="EURUSD",
    )
    workflow_parser.add_argument(
        "--synthetic",
        action="store_true",
    )

    # Trading command.
    trade_parser = sub.add_parser(
        "trade",
        help="Automated trading tools",
    )
    trade_parser.add_argument(
        "action",
        choices=[
            "demo",
            "status",
            "run",
            "panel",
            "history",
            "pause",
            "resume",
            "stop",
            "start",
            "unlock",
            "close",
            "close-all",
            "liquidate",
        ],
    )
    trade_parser.add_argument(
        "--profile",
        default="demo",
        choices=["demo", "live"],
        help="Live requires typed confirmation every run",
    )
    trade_parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
    )
    trade_parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single cycle and exit",
    )
    trade_parser.add_argument(
        "--position",
        default=None,
        help="Position ID for close",
    )
    trade_parser.add_argument(
        "--port",
        type=int,
        default=8765,
    )

    sub.add_parser(
        "telegram-test",
        help="Send a test message to Telegram",
    )

    webhook_parser = sub.add_parser("webhook")
    webhook_parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", 8080)),
    )

    args = parser.parse_args()

    if args.cmd == "demo":
        args.synthetic = True
        cmd_backtest(args)

    elif args.cmd == "backtest":
        cmd_backtest(args)

    elif args.cmd == "scan":
        from .scanner import scan

        scan(
            args.symbols,
            modes=(
                list(MODES)
                if args.mode == "both"
                else [args.mode]
            ),
            notify=not args.no_notify,
            min_grade=args.min_grade,
            dry_run=args.dry_run,
        )

    elif args.cmd == "analyze":
        from .analysis import analyze, format_text

        mode_config = MODES[args.mode]

        if args.synthetic:
            base = synthetic("15m", days=900)

            df = (
                base
                if args.mode == "scalp"
                else resample(base, mode_config["interval"])
            )

            higher_timeframe = (
                resample(base, mode_config["htf"])
                if mode_config["htf"]
                else None
            )

        else:
            df = fetch(
                args.symbol,
                mode_config["interval"],
            )

            higher_timeframe = (
                fetch(args.symbol, mode_config["htf"])
                if mode_config["htf"]
                else None
            )

        result = analyze(
            args.symbol,
            args.mode,
            df,
            higher_timeframe,
            mode_config["htf_name"],
        )

        print(format_text(result))

    elif args.cmd == "validate":
        from .validate import replay, report

        if args.synthetic:
            df = synthetic(
                "15m",
                days=900 if args.mode != "scalp" else 120,
            )

        elif args.csv:
            df = load_csv(
                args.csv,
                "15m",
            )

        else:
            df = fetch(
                args.symbol,
                "15m" if args.mode == "scalp" else "1h",
            )

        spread = (
            args.spread
            if args.spread is not None
            else spread_pips(load_config(), args.symbol)
        )

        result, _ = replay(
            df,
            args.symbol,
            args.mode,
            args.step,
            spread,
            args.min_ratio,
        )

        print(report(result, args.symbol, args.mode))

    elif args.cmd == "dashboard":
        from .dashboard import build, demo_frames
        from .news import sample_news

        output = (
            os.path.dirname(args.out) or "."
            if args.out.endswith(".html")
            else args.out
        )

        if args.demo:
            path = build(
                args.symbols,
                output,
                frames=demo_frames(args.symbols),
                news=sample_news(),
                demo=True,
                inline=True,
            )
        else:
            path = build(
                args.symbols,
                output,
            )

        print(f"dashboard -> {path}")

    elif args.cmd == "news":
        from .news import (
            fetch_news,
            sample_news,
            fetch_headlines,
            sample_headlines,
        )
        from . import newsplay
        from .workflow import evaluate

        cfg = load_config()

        symbols = (
            args.symbols
            or cfg.get("news_trading", {}).get("symbols")
            or ["EURUSD", "XAUUSD"]
        )

        news = (
            sample_news()
            if args.demo
            else fetch_news()
        )

        if not news.get("ok"):
            print(
                "Could not get the economic calendar: "
                + str(news.get("error"))
            )
            return

        headlines = (
            sample_headlines()
            if args.demo
            else fetch_headlines()
        )

        if args.demo:
            from .dashboard import demo_frames

            frames = demo_frames(symbols)

        else:
            from .data import load_frames

            frames = load_frames(
                symbols,
                ["5m", "15m", "1h"],
            )

        pairs = []
        infos = {}

        for symbol in symbols:
            symbol_frames = frames.get(symbol) or {}
            hourly = symbol_frames.get("1h")

            if hourly is None or len(hourly) < 30:
                print(f"{symbol}: no price data, skipped")
                continue

            change = (
                round(
                    (
                        float(hourly["close"].iloc[-1])
                        / float(hourly["close"].iloc[-25])
                        - 1
                    ) * 100,
                    3,
                )
                if len(hourly) > 25
                else 0.0
            )

            try:
                workflow_result = evaluate(
                    symbol,
                    symbol_frames,
                    cfg,
                    news["events"],
                )

            except Exception as exc:
                print(
                    f"{symbol}: trend check failed "
                    f"({type(exc).__name__})"
                )
                workflow_result = {}

            signal_info = {}

            if workflow_result.get("signal"):
                signal = workflow_result["signal"]

                signal_info["15m"] = {
                    "side": signal["direction"],
                    "grade": (
                        "A"
                        if signal["confidence"] >= 80
                        else "B"
                        if signal["confidence"] >= 65
                        else "C"
                    ),
                }

            decimals = (
                5
                if symbol[:3] not in ("XAU", "XAG")
                and "JPY" not in symbol
                else 3
            )

            pairs.append(
                {
                    "symbol": symbol,
                    "dec": decimals,
                    "price": float(hourly["close"].iloc[-1]),
                    "chg": change,
                    "sig": signal_info,
                }
            )

            plan = workflow_result.get("plan") or {}
            trend = plan.get("trend") or {}

            infos[symbol] = {
                "bias": workflow_result.get("bias"),
                "trend": trend.get("structure"),
            }

        play = newsplay.build(
            news["events"],
            pairs,
            None,
            hours_ahead=args.hours,
            symbols=[pair["symbol"] for pair in pairs],
            infos=infos,
            headlines=headlines,
        )

        for item in play["symbols"]:
            verdict = item["verdict"]

            print(
                f"\n=== {item['symbol']} "
                f"{item['price']:.{item['dec']}f} "
                f"({item['chg']:+.2f}% 24h) "
                f"LEAN: {verdict['lean']} "
                f"score {verdict['score']:+d} "
                f"confidence {verdict['confidence']}"
            )

            if verdict["note"]:
                print("  ! " + verdict["note"])

            for reason in verdict["reasons"]:
                print(
                    f"  {reason['pts']:+4d}  "
                    f"{reason['text']}"
                )

            selected_events = [
                event
                for event in item["events"]
                if (
                    not args.currency
                    or event["ccy"] == args.currency.upper()
                )
            ]

            if args.actual and args.event:
                selected_events = [
                    event
                    for event in selected_events
                    if args.event.lower() in event["title"].lower()
                ]

            for event in selected_events:
                print(
                    f"\n  {event['ccy']} {event['title']} "
                    f"[{event['label']}] "
                    f"{pd_time(event['ts'])} India time"
                    + (
                        "  (already released)"
                        if event["past"]
                        else ""
                    )
                )

                print(
                    f"    forecast {event['forecast'] or '-'}   "
                    f"previous {event['previous'] or '-'}"
                )

                scenario = (
                 
