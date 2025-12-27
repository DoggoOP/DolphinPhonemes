#!/usr/bin/env python3
"""
Utility to verify the integrity of dolphin audio assets.

Scans a directory tree for .wav files, records metadata (sample rate, channels,
duration, etc.), and emits a manifest CSV plus a short JSON summary. The script
uses only the standard library so it can run in minimal environments.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Dict, List, Optional
import soundfile as sf


EXPECTED_SAMPLE_RATE = 192_000


def inspect_wav(path: Path) -> Dict[str, Optional[float]]:
    """Collect lightweight metadata for a single WAV file."""
    meta: Dict[str, Optional[float]] = {
        "clip_path": str(path),
        "relative_path": None,
        "sample_rate": None,
        "channels": None,
        "duration_s": None,
        "num_frames": None,
        "sample_width_bytes": None,
        "is_expected_rate": None,
        "error": None,
    }
    try:
        info = sf.info(str(path))
        meta.update(
            {
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "duration_s": info.duration,
                "num_frames": info.frames,
                "sample_width_bytes": None,
                "is_expected_rate": info.samplerate == EXPECTED_SAMPLE_RATE,
                "subtype": info.subtype,
            }
        )
    except RuntimeError as exc:
        meta["error"] = str(exc)
    except Exception as exc:  # pragma: no cover - unexpected failure
        meta["error"] = f"Unhandled error: {exc}"
    return meta


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate dolphin audio assets.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/Whistle_Signals"),
        help="Directory containing .wav files (default: data/Whistle_Signals).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/audio_manifest.csv"),
        help="Path to write the per-file manifest CSV.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/processed/audio_summary.json"),
        help="Path to write the aggregate summary JSON.",
    )
    return parser


def write_manifest(rows: List[Dict[str, Optional[float]]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "relative_path",
        "sample_rate",
        "channels",
        "duration_s",
        "num_frames",
        "sample_width_bytes",
        "subtype",
        "is_expected_rate",
        "error",
    ]
    with output_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_summary(rows: List[Dict[str, Optional[float]]], summary_path: Path) -> None:
    durations = [row["duration_s"] for row in rows if row["duration_s"]]
    sample_rates = Counter(row["sample_rate"] for row in rows if row["sample_rate"])
    channel_counts = Counter(row["channels"] for row in rows if row["channels"])
    error_count = sum(1 for row in rows if row["error"])

    summary = {
        "num_files": len(rows),
        "errors": error_count,
        "duration": {
            "min": min(durations) if durations else None,
            "max": max(durations) if durations else None,
            "median": statistics.median(durations) if durations else None,
        },
        "sample_rates": sample_rates,
        "channels": channel_counts,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w") as fh:
        json.dump(summary, fh, indent=2)


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if not args.root.exists():
        raise SystemExit(f"Audio root {args.root} does not exist.")

    wav_paths = sorted(p for p in args.root.rglob("*.wav"))
    if not wav_paths:
        raise SystemExit(f"No .wav files found under {args.root}")

    rows: List[Dict[str, Optional[float]]] = []
    for wav_path in wav_paths:
        meta = inspect_wav(wav_path)
        meta["relative_path"] = str(wav_path.relative_to(args.root))
        rows.append(meta)

    write_manifest(rows, args.output)
    write_summary(rows, args.summary)

    total = len(rows)
    expected_rate = sum(1 for row in rows if row["is_expected_rate"])
    print(f"Processed {total} files; {expected_rate} match {EXPECTED_SAMPLE_RATE} Hz.")
    print(f"Manifest written to {args.output}")
    print(f"Summary written to {args.summary}")


if __name__ == "__main__":
    main()
