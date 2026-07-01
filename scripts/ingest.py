#!/usr/bin/env python
"""CLI entry point to ingest sample_docs/ (or a custom directory) into the vector store.

Usage:
    python scripts/ingest.py
    python scripts/ingest.py --source-dir path/to/docs --no-reset
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.pipeline import ingest_directory  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the local vector store.")
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Directory containing one subfolder per domain (defaults to sample_docs/).",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Append to the existing collection instead of clearing it first.",
    )
    args = parser.parse_args()

    summary = ingest_directory(root_dir=args.source_dir, reset=not args.no_reset)
    print("Ingestion complete:")
    print(f"  Documents ingested: {summary['documents']}")
    print(f"  Chunks created:     {summary['chunks']}")
    print(f"  Domains found:      {summary['domains']}")


if __name__ == "__main__":
    main()
