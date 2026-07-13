#!/usr/bin/env python3
"""Command-line entrypoint for the local RAG learning project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_ingest(args: argparse.Namespace) -> int:
    if args.verbose:
        from src.verbose import CLI

        print(
            CLI.paint("Starting ingest (verbose)...", CLI.bold, CLI.cyan) + "\n"
            + CLI.paint(
                "  Next pause is usually importing Chroma "
                "(can be slow on network disks).",
                CLI.dim,
                CLI.yellow,
            ),
            file=sys.stderr,
            flush=True,
        )
    # Import here so --help stays fast; Chroma import can be slow.
    from src.pipeline import RAGPipeline

    if args.verbose:
        from src.verbose import CLI

        print(
            CLI.paint("  Modules imported; initializing pipeline...", CLI.cyan),
            file=sys.stderr,
            flush=True,
        )
    pipeline = RAGPipeline(verbose=args.verbose)
    result = pipeline.ingest(Path(args.path), reset=args.reset)
    print(
        f"Ingested {result.documents} document(s) → {result.chunks} chunk(s). "
        f"Collection now has {result.collection_total} chunk(s)."
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    if args.verbose:
        from src.verbose import CLI

        print(
            CLI.paint("Starting ask (verbose)...", CLI.bold, CLI.cyan) + "\n"
            + CLI.paint(
                "  Next pause is usually importing Chroma "
                "(can be slow on network disks).",
                CLI.dim,
                CLI.yellow,
            ),
            file=sys.stderr,
            flush=True,
        )
    from src.pipeline import RAGPipeline

    if args.verbose:
        from src.verbose import CLI

        print(
            CLI.paint("  Modules imported; initializing pipeline...", CLI.cyan),
            file=sys.stderr,
            flush=True,
        )
    pipeline = RAGPipeline(verbose=args.verbose)
    result = pipeline.ask(args.question, top_k=args.top_k)

    from src.verbose import CLI, colours_enabled

    c = CLI if args.verbose and colours_enabled() else None
    answer_h = "=== Answer ===" if c is None else c.paint("=== Answer ===", c.bold, c.green)
    sources_h = "=== Sources ===" if c is None else c.paint("=== Sources ===", c.bold, c.yellow)

    print(f"\n{answer_h}\n")
    print(result.answer)
    print(f"\n{sources_h}\n")
    if not result.sources:
        print("(none)")
        return 0

    for i, chunk in enumerate(result.sources, start=1):
        source = chunk.metadata.get("filename") or chunk.metadata.get("source")
        distance = (
            f"{chunk.distance:.4f}" if chunk.distance is not None else "n/a"
        )
        preview = chunk.text if len(chunk.text) <= 240 else chunk.text[:237] + "..."
        if c is not None:
            head = c.paint(f"[{i}] {source}", c.bold, c.blue)
            dist = c.paint(f"(distance={distance})", c.dim)
            print(f"{head} {dist}")
            print(c.paint(f"    {preview}\n", c.dim))
        else:
            print(f"[{i}] {source} (distance={distance})")
            print(f"    {preview}\n")
    return 0


def _add_verbose(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print each RAG stage (load/chunk/embed/retrieve/...) for learning",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local DIY RAG against LM Studio (chat + embedding-gemma).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Load and index documents into Chroma")
    ingest.add_argument(
        "--path",
        default="data",
        help="File or directory to ingest (default: data/)",
    )
    ingest.add_argument(
        "--reset",
        action="store_true",
        help="Drop the existing collection before ingesting",
    )
    _add_verbose(ingest)
    ingest.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", help="Ask a question over the indexed corpus")
    ask.add_argument("question", help="Question to answer from retrieved context")
    ask.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override TOP_K for this query",
    )
    _add_verbose(ask)
    ask.set_defaults(func=cmd_ask)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # noqa: BLE001 — CLI surface errors cleanly
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
