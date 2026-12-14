"""
Command-line entry point.

Examples:
    python main.py
    python main.py --data-dir data --workers 2
    python main.py --provider ollama --model llama3.2
"""
import argparse
import logging
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from src.chains import build_chains
from src.config import DEFAULT_MODELS, Settings
from src.llm import ensure_llm_ready, get_llm
from src.loaders import discover_documents
from src.pipeline import process_batch
from src.reporting import write_outputs

logger = logging.getLogger("main")
LOG_FILE = Path("logs") / "app.log"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Customer Complaint & Case Processing System")
    parser.add_argument("--data-dir", help="Input folder (default: DATA_DIR in .env)")
    parser.add_argument("--output-dir", help="Output folder (default: OUTPUT_DIR in .env)")
    parser.add_argument("--provider", choices=sorted(DEFAULT_MODELS),
                        help="LLM provider (default: LLM_PROVIDER in .env)")
    parser.add_argument("--model", help="Model name (default: LLM_MODEL in .env)")
    parser.add_argument("--workers", type=int, help="Parallel workers (default: MAX_WORKERS in .env)")
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> Settings:
    """Start from .env, then apply only the options the user actually passed."""
    settings = Settings.from_env()
    overrides = {}

    if args.provider and args.provider != settings.provider:
        overrides["provider"] = args.provider
        overrides["model"] = DEFAULT_MODELS[args.provider]  # default model of the new provider
    if args.model:
        overrides["model"] = args.model
    if args.data_dir:
        overrides["data_dir"] = Path(args.data_dir)
    if args.output_dir:
        overrides["output_dir"] = Path(args.output_dir)
    if args.workers is not None:
        overrides["max_workers"] = args.workers

    # Settings is frozen, so replace() returns a NEW object with the changes
    settings = replace(settings, **overrides)

    if settings.max_workers < 1:
        raise ValueError("Workers must be at least 1")
    return settings


def setup_logging(level: str) -> None:
    """Log to the console and to logs/app.log."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=level,  # an unknown level like "FOO" raises ValueError
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(LOG_FILE, encoding="utf-8")],
    )
    # httpx logs every HTTP call to Ollama at INFO; keep only its warnings
    logging.getLogger("httpx").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # ---- startup: settings, logging, input files, LLM (fail fast, exit code 2) ----
    try:
        settings = build_settings(args)
        setup_logging(settings.log_level)
        paths = discover_documents(settings.data_dir)
        ensure_llm_ready(settings)  # Ollama running + model pulled
        chains = build_chains(get_llm(settings), settings.max_retries)
    except (FileNotFoundError, ValueError, ImportError, ConnectionError) as e:
        logger.error("Startup failed: %s", e)
        return 2

    if not paths:
        logger.warning("No supported files found in %s", settings.data_dir)
        return 1

    logger.info("Processing %d file(s) with %s / %s, %d worker(s)",
                len(paths), settings.provider, settings.model, settings.max_workers)

    # ---- run ----
    start = time.perf_counter()
    results = process_batch(paths, chains, settings.max_workers)
    try:
        report = write_outputs(results, settings.output_dir)
    except OSError as e:  # e.g. PermissionError when the CSV is open in Excel
        logger.error("Could not write outputs (is final_report.csv open in Excel?): %s", e)
        return 1

    counts = Counter(r.status for r in results)
    logger.info("Done in %.1f sec: %d success, %d skipped, %d failed",
                time.perf_counter() - start,
                counts["success"], counts["skipped"], counts["failed"])
    logger.info("Report written to %s", report)

    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())