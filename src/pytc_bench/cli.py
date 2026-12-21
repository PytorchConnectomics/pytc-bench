"""Noninteractive command line for dataset management and scoring."""

import argparse
import json
import sys
from pathlib import Path
from pickle import UnpicklingError
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import yaml

from .card import discover_cards, get_card
from .errors import PolicyError
from .fetch import fetch_dataset, measure_dataset
from .layout import dataset_paths, field_location
from .objects import load_manifest, pin_objects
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
        if name not in ("list", "check", "pin-objects"):
            cmd.add_argument("id", help="dataset id")
        return cmd

    command("list", "list dataset cards")
    command("check", "validate all cards")
    pin = command("pin-objects", "pin an anonymous S3 prefix and print its source block")
    pin.add_argument("--name", required=True)
    pin.add_argument("--url", required=True)
    pin.add_argument("--out", required=True, type=Path)
    pin.add_argument("--local", type=Path, help="mirror of the prefix to check against S3 ETags")
    command("info", "show one card")
    fetch = command("fetch", "cache sources and prepare canonical volumes")
    measure = command("measure", "print the volumes block from verified sources")
    for cmd in (fetch, measure):
        cmd.add_argument(
            "--source-file",
            action="append",
            default=[],
            metavar="NAME=PATH",
            help="verified source file or object prefix directory",
        )
    fetch.add_argument("--force", action="store_true", help="prepare again even if verified")
    command("verify", "verify the cached dataset").add_argument(
        "--shallow", action="store_true", help="skip reading array contents"
    )
    path = command("path", "print a canonical file path")
    path.add_argument("volume")
    path.add_argument("--field", default="image")
    command("paths", "list volume paths and remote images").add_argument("--split")
    nodes = command("nodes", "export skeleton nodes in scoring order")
    nodes.add_argument("--split", required=True)
    nodes.add_argument("--out", required=True)
    score = command("eval", "score a local prediction and save a receipt")
    score.add_argument("--split", required=True)
    score.add_argument("--region")
    score.add_argument("--final", action="store_true", help="log a public test evaluation")
    prediction = score.add_mutually_exclusive_group(required=True)
    prediction.add_argument("--pred", help="prediction HDF5 or directory of <volume>.h5 files")
    prediction.add_argument("--pred-lut", help="node-to-segment LUT HDF5")
    compare = command(
        "compare", "compare a fixed SNEMI prediction with an explicit local reference"
    )
    compare.add_argument("--pred", required=True, type=Path, help="full prediction HDF5")
    compare.add_argument("--reference", required=True, type=Path, help="full reference HDF5")
    compare.add_argument("--reference-key", default="main")
    pack = command("pack-submission", "write a full-volume submission")
    pack.add_argument("--pred", required=True, help="prediction HDF5")
    for cmd in (score, compare, pack):
        cmd.add_argument("--pred-key", default="main")
    score.add_argument("--out", help="receipt path")
    compare.add_argument("--out", help="write the retrospective report to a new JSON file")
    pack.add_argument("--out", required=True, help="submission HDF5 path")
    return parser


def _run(args):
    if args.command == "pin-objects":
        return pin_objects(args.url, args.out, args.local, name=args.name)
    if args.command in ("list", "check"):
        cards = discover_cards()
        if args.command == "check":
            for card in cards.values():
                for source in card.sources:
                    if source.objects not in (None, "FILL:"):
                        load_manifest(card, source)
            return {"ok": True, "cards": list(cards)}
        return [
            {"id": c.id, "version": c.version, "status": c.status, "title": c.title}
            for c in cards.values()
        ]

    card = get_card(args.id)
    if args.command == "info":
        return card.to_dict()
    if args.command in ("fetch", "measure"):
        overrides = {}
        for value in args.source_file:
            name, _, path = value.partition("=")
            if not path or name not in {s.name for s in card.sources} or name in overrides:
                raise UsageError(f"Expected a unique card source NAME=PATH, got {value!r}")
            overrides[name] = path
        if args.command == "measure":
            return measure_dataset(card, source_files=overrides)
        return fetch_dataset(card, force=args.force, source_files=overrides)
    if args.command == "verify":
        result = verify_dataset(card, deep=not args.shallow)
        require_verified(result)
        return result
    if args.command == "path":
        return field_location(card, args.volume, args.field)
    if args.command == "paths":
        return dataset_paths(card, args.split)
    if args.command == "nodes":
        from .evaluate import export_nodes

        return export_nodes(card, args.split, args.out)
    if args.command == "compare":
        from .evaluate import compare

        return compare(
            card,
            args.pred,
            args.reference,
            pred_key=args.pred_key,
            reference_key=args.reference_key,
            out=args.out,
        )
    if args.command == "eval":
        from .evaluate import evaluate, receipt_path

        receipt = evaluate(
            card,
            args.split,
            args.pred,
            args.region,
            args.pred_key,
            pred_lut=args.pred_lut,
            final=args.final,
            save=True,
            out=args.out,
        )
        return {**receipt, "receipt_path": str(receipt_path(receipt, args.out))}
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
        elif args.command in ("measure", "pin-objects"):
            print(yaml.safe_dump(result, sort_keys=False, default_flow_style=None), end="")
        elif args.command == "paths":
            for entry in result:
                for field in entry["fields"].values():
                    print(field["path"] if "path" in field else field["remote"]["url"])
        elif args.command in ("path", "nodes", "pack-submission"):
            print(result["path"] if "path" in result else result["remote"]["url"])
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
        UnpicklingError,
        ParseError,
    ) as exc:
        print(f"pytc-bench: {exc}", file=sys.stderr)
        if "--json" in argv:
            print(json.dumps({"error": {"type": type(exc).__name__, "message": str(exc)}}))
        if isinstance(exc, UsageError):
            return 2
        if isinstance(exc, PolicyError):
            return 3
        return 1
