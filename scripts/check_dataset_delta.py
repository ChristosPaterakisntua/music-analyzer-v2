"""
Reports the difference between `labels.json` and the parsed dataset, so you can
see exactly which tracks still need work before training.

For every track in the manifest it checks:
  1. does its `.npz` already exist in the parsed directory (e.g. Google Drive)?
  2. (if not) does its raw `.mp3` already exist locally?

Usage:
    python scripts/check_dataset_delta.py
    python scripts/check_dataset_delta.py --parsed-dir "G:\\...\\parsed_dataset" --raw-dir "C:\\...\\raw"
    python scripts/check_dataset_delta.py --list-missing

Environment overrides (same as music_analyzer_v2.utils):
    MA2_RAW_DATASET, MA2_PARSED_DATASET, MA2_LABELS_PATH
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# allow `import music_analyzer_v2.utils` from the src/ layout
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from music_analyzer_v2.utils import get_path_from_id, relative_audio_path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def default_parsed_dir() -> Path:
    return _env_path("MA2_PARSED_DATASET", REPO_ROOT / "parsed_dataset")


def default_labels_path(parsed_dir: Path) -> Path:
    return _env_path("MA2_LABELS_PATH", parsed_dir / "labels.json")


def default_raw_dir() -> Path:
    return _env_path("MA2_RAW_DATASET", REPO_ROOT / "mtg-jamendo-dataset") / "dataset"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check which tracks still need processing / downloading."
    )
    parser.add_argument("--labels", type=Path, default=None,
                        help="labels.json (default: MA2_LABELS_PATH or <parsed>/labels.json)")
    parser.add_argument("--parsed-dir", type=Path, default=None,
                        help="dir holding .npz (default: MA2_PARSED_DATASET or <repo>/parsed_dataset)")
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="dir holding raw .mp3 (default: MA2_RAW_DATASET/dataset)")
    parser.add_argument("--list-missing", action="store_true",
                        help="print the ids of tracks that are missing a .npz")
    args = parser.parse_args()

    parsed_dir = (args.parsed_dir or default_parsed_dir()).resolve()
    labels_path = args.labels or default_labels_path(parsed_dir)
    raw_dir = (args.raw_dir or default_raw_dir()).resolve()

    if not labels_path.exists():
        print(f"ERROR: labels.json not found: {labels_path}")
        return 1

    entries = json.loads(labels_path.read_text(encoding="utf-8"))

    missing_npz: list[dict] = []
    for entry in entries:
        track_id = entry.get("id")
        if track_id is None:
            continue
        if get_path_from_id(track_id, directory=parsed_dir).exists():
            continue
        missing_npz.append(entry)

    missing_audio: list[dict] = []
    for entry in missing_npz:
        rel = relative_audio_path(entry.get("audio") or "")
        if not (raw_dir / rel).exists():
            missing_audio.append(entry)

    total = len(entries)
    have = total - len(missing_npz)
    need_process = len(missing_npz) - len(missing_audio)
    need_download = len(missing_audio)

    print(f"labels.json tracks : {total}")
    print(f"  .npz present     : {have}")
    print(f"  missing .npz     : {len(missing_npz)}")
    print(f"    -> process only: {need_process}  (audio already local)")
    print(f"    -> download+proc: {need_download}  (audio missing)")

    if args.list_missing and missing_npz:
        print("\nMissing track ids:")
        for entry in missing_npz:
            print(f"  {entry.get('id')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
