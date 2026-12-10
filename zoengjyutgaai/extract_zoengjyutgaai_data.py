#!/usr/bin/env python3
"""
Extract the "default" config of CanCLID/zoengjyutgaai (all splits) into
.wav files plus a metadata file whose columns match the Hugging Face
Dataset Viewer / Data Studio table for this dataset:

    id | episode_id | audio | audio_duration | transcription

The `audio` column is replaced by `file_name`, a path (relative to the
metadata file) to the extracted .wav clip -- everything else is kept as-is,
so the output doubles as a Hugging Face `AudioFolder`-compatible dataset.

Output layout:

    <out_dir>/
      saamgwokjinji/
        audio/*.wav
        metadata.csv
        metadata.jsonl
      seoiwuzyun/
        audio/*.wav
        metadata.csv
        metadata.jsonl
      mouzaakdung/
        audio/*.wav
        metadata.csv
        metadata.jsonl
      lukdinggei/
        audio/*.wav
        metadata.csv
        metadata.jsonl

Usage:
    pip install "datasets>=2.19" "soundfile>=0.12.1" tqdm huggingface_hub

    python extract_zoengjyutgaai_data.py
    python extract_zoengjyutgaai_data.py --out-dir /my/data --hf-cache-dir /my/cache
    python extract_zoengjyutgaai_data.py --splits saamgwokjinji,mouzaakdung --limit 200  # smoke test
    python extract_zoengjyutgaai_data.py --no-streaming                  # faster, needs more disk

Notes:
    - The 4 splits (saamgwokjinji, seoiwuzyun, mouzaakdung, lukdinggei) total
      ~117k audio clips / ~188 hours / ~22.6 GB. Downloading/extracting all
      of it can take a long time and a large amount of disk space. Use
      --limit while testing.
    - Source audio is stored as Opus. It is decoded via the `datasets`
      Audio feature (which relies on `soundfile`, i.e. libsndfile) and
      re-encoded as .wav. `soundfile>=0.12.1` bundles a libsndfile build
      with Ogg/Opus read support, so no extra system packages should be
      needed.
    - If the dataset ever requires accepting terms on the Hub, run
      `huggingface-cli login` first (or pass --token) so requests are
      authenticated.
    - Re-running the script skips .wav files that already exist, so it is
      safe to interrupt and resume.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_ID = "CanCLID/zoengjyutgaai"
CONFIG_NAME = "default"
ALL_SPLITS = ["saamgwokjinji", "seoiwuzyun", "mouzaakdung", "lukdinggei"]
DEFAULT_OUT_DIR = BASE_DIR / "extracted"
# Kept off $HOME by default (mirrors the convention used elsewhere in this
# directory) but overridable via --hf-cache-dir.
DEFAULT_HF_CACHE_DIR = BASE_DIR / "hf_cache"

# Column order exactly as shown in the Hub dataset viewer, with `audio`
# swapped for `file_name` (relative path to the extracted .wav).
METADATA_COLUMNS = [
    "file_name",
    "id",
    "episode_id",
    "audio_duration",
    "transcription",
]


def sanitize(value) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def build_filename(example: dict, index: int) -> str:
    clip_id = example.get("id")
    episode_id = example.get("episode_id")
    if clip_id is None:
        return f"{index:08d}.wav"
    if episode_id is None:
        return f"{sanitize(clip_id)}.wav"
    return f"{sanitize(episode_id)}_{sanitize(clip_id)}.wav"


def write_wav(audio: dict, filepath: Path) -> None:
    """Write a decoded {array, sampling_rate} audio dict as a .wav file."""
    import soundfile as sf

    sf.write(filepath, audio["array"], audio["sampling_rate"])


def extract_split(
    split: str,
    out_dir: Path,
    streaming: bool,
    limit: int | None,
    token: str | None,
    overwrite: bool,
) -> None:
    # Imported here (not at module load) so HF_HOME/HF_DATASETS_CACHE/HF_HUB_CACHE
    # are guaranteed to be set to the user's chosen --hf-cache-dir before these
    # libraries read them.
    from datasets import Audio, load_dataset
    from huggingface_hub.utils import HfHubHTTPError
    from tqdm import tqdm

    split_dir = out_dir / split
    audio_dir = split_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{split}] loading {DATASET_ID} (config={CONFIG_NAME}, streaming={streaming}) ...")
    try:
        ds = load_dataset(DATASET_ID, CONFIG_NAME, split=split, streaming=streaming, token=token)
    except HfHubHTTPError as exc:
        raise SystemExit(
            f"Failed to access {DATASET_ID}. If this dataset requires accepting terms on the "
            f"Hub, run `huggingface-cli login` and/or pass --token. Original error: {exc}"
        )

    # Decode Opus -> PCM samples so we can re-encode as .wav.
    ds = ds.cast_column("audio", Audio(decode=True))

    total = None
    if limit is not None:
        ds = itertools.islice(ds, limit)
        total = limit
    elif not streaming:
        total = len(ds)

    csv_path = split_dir / "metadata.csv"
    jsonl_path = split_dir / "metadata.jsonl"

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_f, open(
        jsonl_path, "w", encoding="utf-8"
    ) as jsonl_f:
        writer = csv.DictWriter(csv_f, fieldnames=METADATA_COLUMNS)
        writer.writeheader()

        n_written = n_skipped_existing = 0
        for i, example in enumerate(tqdm(ds, total=total, desc=f"{split}", unit="clip")):
            file_name = build_filename(example, i)
            wav_path = audio_dir / file_name

            if overwrite or not wav_path.exists():
                write_wav(example["audio"], wav_path)
            else:
                n_skipped_existing += 1

            row = {
                "file_name": f"audio/{file_name}",
                "id": example.get("id"),
                "episode_id": example.get("episode_id"),
                "audio_duration": example.get("audio_duration"),
                "transcription": example.get("transcription"),
            }
            writer.writerow(row)
            jsonl_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_written += 1

    print(
        f"[{split}] done: {n_written} rows written to {csv_path.name}/{jsonl_path.name} "
        f"({n_skipped_existing} .wav files already existed and were kept as-is)"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default=",".join(ALL_SPLITS),
        help=f"Comma-separated list of splits to extract (default: all of {ALL_SPLITS})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only extract the first N examples per split (useful for a smoke test)",
    )
    parser.add_argument(
        "--no-streaming",
        dest="streaming",
        action="store_false",
        help="Download the full split locally first instead of streaming row-by-row "
        "(faster per-row, needs much more disk space for the cache)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face Hub token (defaults to the token from `huggingface-cli login`)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract .wav files even if they already exist",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=DEFAULT_HF_CACHE_DIR,
        help=f"Directory for the Hugging Face hub/datasets cache (default: {DEFAULT_HF_CACHE_DIR})",
    )
    parser.set_defaults(streaming=True)
    return parser.parse_args()


def main():
    args = parse_args()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = set(splits) - set(ALL_SPLITS)
    if unknown:
        raise SystemExit(f"Unknown split(s) {sorted(unknown)}; valid splits are {ALL_SPLITS}")

    args.hf_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(args.hf_cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(args.hf_cache_dir / "datasets")
    os.environ["HF_HUB_CACHE"] = str(args.hf_cache_dir / "hub")
    print(f"Using HF cache dir: {args.hf_cache_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        extract_split(
            split=split,
            out_dir=args.out_dir,
            streaming=args.streaming,
            limit=args.limit,
            token=args.token,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
