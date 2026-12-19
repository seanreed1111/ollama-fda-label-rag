"""The keyless-rag command: `keyless-rag index` builds the index."""

from __future__ import annotations

import argparse
import asyncio
import logging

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
        settings.ollama_url, timeout_seconds=settings.http_timeout_seconds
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
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.command == "index":
        return asyncio.run(run_index(Settings()))
    return 2
