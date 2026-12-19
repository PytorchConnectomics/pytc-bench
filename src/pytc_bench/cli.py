"""Noninteractive command line for dataset management and scoring."""

import argparse
import json
import sys
from dataclasses import asdict
from zipfile import BadZipFile

from .card import discover_cards, get_card
from .errors import PolicyError
from .fetch import fetch_dataset
from .layout import field_path
from .submission import pack_submission
from .verify import require_verified, verify_dataset


class UsageError(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def _parser() -> Parser:
    parser = Parser(prog="pytc-bench", allow_abbrev=False)
    parser.add_argument("--json", action="store_true", help="emit a JSON result")
    common = Parser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        cmd = sub.add_parser(name, parents=[common], help=help_text, allow_abbrev=False)
        if name not in ("list", "check"):
            cmd.add_argument("id", help="dataset id")
        return cmd

    command("list", "list dataset cards")
    command("check", "validate all cards")
    command("info", "show one card")
    fetch = command("fetch", "cache sources and prepare canonical volumes")
    fetch.add_argument("--source-file", action="append", default=[], metavar="NAME=PATH")
    fetch.add_argument("--force", action="store_true", help="prepare again even if verified")
    command("verify", "verify the cached dataset").add_argument(
        "--shallow", action="store_true", help="skip reading array contents"
    )
    path = command("path", "print a canonical file path")
    path.add_argument("volume")
    path.add_argument("--field", default="image")
    score = command("eval", "score a local prediction and save a receipt")
    score.add_argument("--split", required=True)
    score.add_argument("--region")
    pack = command("pack-submission", "write a full-volume submission")
    for cmd in (score, pack):
        cmd.add_argument("--pred", required=True, help="prediction HDF5")
        cmd.add_argument("--pred-key", default="main")
        cmd.add_argument("--out", required=cmd is pack)
    return parser


def _run(args):
    if args.command in ("list", "check"):
        cards = discover_cards()
        if args.command == "check":
            return {"ok": True, "cards": list(cards)}
        return [
            {"id": c.id, "version": c.version, "status": c.status, "title": c.title}
            for c in cards.values()
        ]

    card = get_card(args.id)
    if args.command == "info":
        return asdict(card)
    if args.command == "fetch":
        overrides = {}
        for value in args.source_file:
            name, _, path = value.partition("=")
            if not path or name not in {s.name for s in card.sources} or name in overrides:
                raise UsageError(f"Expected a unique card source NAME=PATH, got {value!r}")
            overrides[name] = path
        return fetch_dataset(card, force=args.force, source_files=overrides)
    if args.command == "verify":
        result = verify_dataset(card, deep=not args.shallow)
        require_verified(result)
        return result
    if args.command == "path":
        return {"path": str(field_path(card, args.volume, args.field))}
    if args.command == "eval":
        from .evaluate import evaluate, write_receipt

        receipt = evaluate(card, args.split, args.pred, args.region, args.pred_key)
        return {**receipt, "receipt_path": str(write_receipt(receipt, args.out))}
    if args.command == "pack-submission":
        return pack_submission(card, args.pred, args.out, args.pred_key)
    raise UsageError(args.command)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        args = _parser().parse_args(argv)
        result = _run(args)
        if args.json:
            print(json.dumps(result, allow_nan=False))
        elif args.command == "list":
            for row in result:
                print("{id}@{version}\t{status}\t{title}".format(**row))
        elif args.command == "eval":
            print(result["receipt_path"])
        elif args.command in ("path", "pack-submission"):
            print(result["path"])
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (
        ValueError,
        OSError,
        ImportError,
        KeyError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        BadZipFile,
    ) as exc:
        print(f"pytc-bench: {exc}", file=sys.stderr)
        if "--json" in argv:
            print(json.dumps({"error": {"type": type(exc).__name__, "message": str(exc)}}))
        if isinstance(exc, UsageError):
            return 2
        if isinstance(exc, PolicyError):
            return 3
        return 1
