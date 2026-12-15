"""CLI entrypoint and systemd-friendly polling daemon for ics-hw-sync."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from pathlib import Path

from .config import load_config
from .state import StateStore
from .sync import SyncEngine

logger = logging.getLogger("ics_hw_sync")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
    )
    # Keep httpx INFO logs quiet unless DEBUG is enabled
    if level.upper() != "DEBUG":
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ics-hw-sync",
        description="Extract homework tasks from ICS calendar feeds and sync to Vikunja.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single sync cycle and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and parse feeds and log planned actions without calling Vikunja or writing state",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = load_config(args.config)
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    _configure_logging(config.logging.level)

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("Received signal %s; shutting down gracefully...", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if args.dry_run:
        db_path: str | Path = ":memory:"
    else:
        raw_db = Path(config.state.db_path)
        if not raw_db.is_absolute():
            # Anchor relative state.db paths to the config.yaml directory so systemd/CLI
            # invocations from different working directories share the same state store.
            db_path = (Path(args.config).resolve().parent / raw_db).resolve()
        else:
            db_path = raw_db
        logger.info("Using state database: %s", db_path)

    with StateStore(db_path) as state:
        engine = SyncEngine(config, state)
        try:
            if not args.dry_run:
                engine.initialize_users()

            if args.once or args.dry_run:
                summary = engine.run_once(dry_run=args.dry_run)
                return 1 if summary.errors else 0

            interval = config.polling.interval_seconds
            logger.info("Starting polling loop (interval=%ds)", interval)
            while not stop_event.is_set():
                try:
                    engine.run_once(dry_run=False)
                except Exception:
                    logger.exception("Unhandled error during sync cycle")
                stop_event.wait(timeout=interval)
        finally:
            engine.close()

    logger.info("Shutdown complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
