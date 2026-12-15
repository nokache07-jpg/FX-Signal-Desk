"""CLI for the K FX Signals research registry.

Examples:
  python -m fxbot.research status
  python -m fxbot.research source add --type video --title "Example" --locator "https://..."
  python -m fxbot.research candidate validate candidate.json
  python -m fxbot.research experiment gate experiment.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .governance import assess_promotion
from .ingest import import_local_file, import_webpage\nfrom .extraction import extract_source\nfrom .providers import provider_from_env
from .models import SOURCE_TYPES, can_process_source, validate_candidate
from .store import research_status, save_record


def _read_json(path: str) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("input file must contain one JSON object")
    return value


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fxbot.research")
    parser.add_argument("--root", default=".research", help="research registry directory")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="show the research registry inventory")

    source = sub.add_parser("source", help="manage source metadata")
    source_sub = source.add_subparsers(dest="source_command", required=True)
    add_source = source_sub.add_parser("add", help="register a source")
    add_source.add_argument("--type", dest="source_type", required=True)
    add_source.add_argument("--title", required=True)
    add_source.add_argument("--locator", required=True)
    add_source.add_argument(
        "--permission",
        default="unknown",
        choices=[
            "unknown", "public_domain", "open_license", "licensed",
            "user_provided", "permission_granted", "restricted",
        ],
    )
    add_source.add_argument("--creator")
    add_source.add_argument("--published-at")
    add_source.add_argument("--language")
    add_source.add_argument("--notes")

    import_file = source_sub.add_parser("import-file", help="import a user-provided text/document/transcript file")
    import_file.add_argument("--file", required=True)
    import_file.add_argument("--type", dest="source_type", default="transcript", choices=sorted(SOURCE_TYPES))
    import_file.add_argument("--title")
    import_file.add_argument("--creator")
    import_file.add_argument("--language")
    import_file.add_argument("--max-bytes", type=int, default=5 * 1024 * 1024)

    import_url = source_sub.add_parser("import-url", help="register or import a public HTTPS webpage")
    import_url.add_argument("--url", required=True)
    import_url.add_argument(
        "--permission",
        default="unknown",
        choices=["unknown", "public_domain", "open_license", "licensed", "permission_granted", "restricted", "user_provided"],
        help="must accurately reflect your permission to process the page; unknown only registers metadata",
    )
    import_url.add_argument("--title")
    import_url.add_argument("--creator")
    import_url.add_argument("--language")
    import_url.add_argument("--timeout", type=float, default=12)
    import_url.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024)

    candidate = sub.add_parser("candidate", help="validate or register strategy candidates")
    candidate_sub = candidate.add_subparsers(dest="candidate_command", required=True)
    candidate_validate = candidate_sub.add_parser("validate", help="validate a candidate JSON file")
    candidate_validate.add_argument("file")
    candidate_add = candidate_sub.add_parser("add", help="validate and register a candidate JSON file")
    candidate_add.add_argument("file")

    extract = sub.add_parser("extract", help="extract evidence-linked knowledge from an imported source")\n    extract.add_argument("source_id", help="registered source ID")\n    extract.add_argument("--base-url", help="OpenAI-compatible API base URL; otherwise KFX_LLM_BASE_URL")\n    extract.add_argument("--model", help="model name; otherwise KFX_LLM_MODEL")\n    extract.add_argument("--timeout", type=float, default=None)\n    extract.add_argument("--chunk-chars", type=int, default=10000)\n\n    experiment = sub.add_parser("experiment", help="register and screen experiment reports")
    experiment_sub = experiment.add_subparsers(dest="experiment_command", required=True)
    experiment_add = experiment_sub.add_parser("add", help="register an experiment JSON file")
    experiment_add.add_argument("file")
    experiment_gate = experiment_sub.add_parser("gate", help="check an experiment against promotion policy")
    experiment_gate.add_argument("file")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root

    try:
        if args.command == "status":
            _print(research_status(root))
            return 0

        if args.command == "source" and args.source_command == "add":
            record = {
                "source_type": args.source_type,
                "title": args.title,
                "locator": args.locator,
                "processing_permission": args.permission,
                "creator": args.creator,
                "published_at": args.published_at,
                "language": args.language,
                "notes": args.notes,
            }
            record = {key: value for key, value in record.items() if value is not None}
            path = save_record(root, "sources", record)
            _print({
                "saved_to": str(path),
                "source_id": path.stem,
                "processing_allowed": can_process_source(record | {"source_id": path.stem}),
            })
            return 0

        if args.command == "source" and args.source_command == "import-file":
            result = import_local_file(
                args.file,
                root=root,
                source_type=args.source_type,
                title=args.title,
                creator=args.creator,
                language=args.language,
                max_bytes=args.max_bytes,
            )
            _print(result)
            return 0

        if args.command == "source" and args.source_command == "import-url":
            result = import_webpage(
                args.url,
                root=root,
                processing_permission=args.permission,
                title=args.title,
                creator=args.creator,
                language=args.language,
                timeout=args.timeout,
                max_bytes=args.max_bytes,
            )
            _print(result)
            return 0

        if args.command == "extract":\n            provider = provider_from_env(\n                base_url=args.base_url, model=args.model, timeout=args.timeout\n            )\n            _print(extract_source(root, args.source_id, provider, chunk_chars=args.chunk_chars))\n            return 0\n\n        if args.command == "candidate":
            record = validate_candidate(_read_json(args.file))
            if args.candidate_command == "validate":
                _print({
                    "valid": True,
                    "strategy_id": record["strategy_id"],
                    "execution_status": record["execution_status"],
                })
                return 0
            path = save_record(root, "candidates", record)
            _print({"saved_to": str(path), "strategy_id": record["strategy_id"]})
            return 0

        if args.command == "experiment":
            record = _read_json(args.file)
            if args.experiment_command == "add":
                path = save_record(root, "experiments", record)
                _print({"saved_to": str(path), "experiment_id": record["experiment_id"]})
                return 0
            _print(assess_promotion(record))
            return 0

        parser.error("unsupported command")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[research] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
