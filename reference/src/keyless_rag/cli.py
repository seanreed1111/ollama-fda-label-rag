"""The keyless-rag command: `index` builds the index, `smoke` asks the smoke set."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from keyless_rag.dailymed import DailyMedClient, DailyMedError
from keyless_rag.indexer import IndexBuildError, build_index
from keyless_rag.labels import load_labels
from keyless_rag.ollama import OllamaClient
from keyless_rag.parse.spl import SplError
from keyless_rag.settings import Settings
from keyless_rag.wiring import open_store

log = logging.getLogger("keyless_rag.cli")


async def run_index(settings: Settings) -> int:
    labels = load_labels(settings.labels_file)
    ollama = OllamaClient(
        settings.ollama_url, timeout_seconds=settings.embed_timeout_seconds
    )
    try:
        async with (
            open_store(settings) as store,
            DailyMedClient(
                settings.dailymed_url, timeout_seconds=settings.http_timeout_seconds
            ) as source,
        ):
            await build_index(
                labels=labels,
                store=store,
                source=source,
                embedder=ollama,
                settings=settings,
            )
    except (IndexBuildError, DailyMedError, SplError) as exc:
        log.error("index build failed: %s", exc)
        return 1
    finally:
        await ollama.aclose()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="keyless-rag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="download, chunk, embed and store the labels")
    commands.add_parser("gate", help="deterministic checks of a built stack (CI)")
    smoke = commands.add_parser("smoke", help="ask a running API the smoke questions")
    smoke.add_argument("base_url", help="for example http://127.0.0.1:8000")
    smoke.add_argument("file", type=Path, help="for example evals/smoke.yaml")
    smoke.add_argument("--report", type=Path, help="write a Markdown table here too")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx2").setLevel(
        logging.WARNING
    )  # one line per request is noise
    if args.command == "index":
        return asyncio.run(run_index(Settings()))
    if args.command == "gate":
        from keyless_rag.gate import main as gate_main

        return gate_main()
    if args.command == "smoke":
        from keyless_rag.smoke import run_smoke

        return run_smoke(args.base_url, args.file, report=args.report)
    return 2
