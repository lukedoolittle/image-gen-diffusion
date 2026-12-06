"""Command line for the studio API and for LoRA training."""

from __future__ import annotations

import argparse
import sys

from proxyfirefly.dataset import inspect_dataset
from proxyfirefly.errors import UserError
from proxyfirefly.paths import project_root, resolve_inside
from proxyfirefly.train_config import load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proxyfirefly", description="ProxyFirefly PyTorch studio")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the local sampler API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=47422)

    train = sub.add_parser("train", help="Check a dataset or train a LoRA")
    train_sub = train.add_subparsers(dest="train_command", required=True)
    validate = train_sub.add_parser("validate", help="Check images and captions without training")
    validate.add_argument("--dataset", required=True)
    run = train_sub.add_parser("run", help="Train a LoRA. Downloads the base weights and uses the GPU.")
    run.add_argument("--config", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            _serve(args.host, args.port)
        elif args.train_command == "validate":
            _validate(args.dataset)
        else:
            _run(args.config)
    except UserError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc


def _serve(host: str, port: int) -> None:
    import uvicorn

    from proxyfirefly.api import create_app

    uvicorn.run(create_app(), host=host, port=port)


def _validate(dataset: str) -> None:
    folder = resolve_inside(project_root(), dataset)
    report = inspect_dataset(folder)
    print(f"Images: {report.images}")
    print(f"Captions: {report.captions}")
    for warning in report.warnings:
        print(f"Warning: {warning}")
    for name in report.missing_captions:
        print(f"Missing caption: {name}")
    for name in report.unreadable:
        print(f"Unreadable: {name}")
    if report.error:
        print(report.error, file=sys.stderr)
        raise SystemExit(1)
    if not report.ok:
        raise SystemExit(1)
    print("Dataset is ready to train.")


def _run(config_path: str) -> None:
    path = resolve_inside(project_root(), config_path)
    if not path.is_file():
        raise UserError(f"No config at {config_path}.")
    config = load_config(path)
    dataset = resolve_inside(project_root(), config.dataset)
    from proxyfirefly.trainer import run_training

    run_training(config, dataset)
