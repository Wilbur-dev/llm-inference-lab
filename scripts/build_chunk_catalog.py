#!/usr/bin/env python3
"""Export stable document/chunk IDs and text for human benchmark labeling."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.chunk_catalog import build_chunk_catalog, write_chunk_catalog

DEFAULT_MANIFEST = (
    ROOT
    / "data"
    / "benchmark"
    / "corpus"
    / "history_industrial_revolution"
    / "manifest.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "data"
    / "benchmark"
    / "derived"
    / "industrial_revolution_v1_chunk_catalog.jsonl"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a deterministic chunk catalog from a frozen corpus"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    records = build_chunk_catalog(args.manifest)
    write_chunk_catalog(args.output, records)
    document_count = len({record["document_id"] for record in records})
    print(f"Wrote {len(records)} chunks from {document_count} documents")
    print(args.output)


if __name__ == "__main__":
    main()
