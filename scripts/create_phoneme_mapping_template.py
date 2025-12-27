#!/usr/bin/env python3
"""
Create a template JSON for mapping feature clusters to phoneme catalog IDs.

The script inspects models/alphabet_summary.json (produced by run_clustering.py)
and writes models/cluster_to_phoneme_template.json with every cluster id mapped
to an empty phoneme entry and notes field.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate phoneme mapping template.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("models/alphabet_summary.json"),
        help="Path to alphabet summary JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/cluster_to_phoneme_template.json"),
        help="Output template file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = json.loads(args.summary.read_text())
    cluster_ids = sorted(int(cid) for cid in summary["feature_counts"].keys())
    template = {
        str(cid): {"phoneme_id": "", "notes": ""}
        for cid in cluster_ids
    }
    args.output.write_text(json.dumps(template, indent=2))
    print(f"Template written to {args.output}. Fill in phoneme_id using models/phoneme_catalog.json.")


if __name__ == "__main__":
    main()
