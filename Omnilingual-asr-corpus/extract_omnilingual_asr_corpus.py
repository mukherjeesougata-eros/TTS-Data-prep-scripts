#!/usr/bin/env python3
"""
Extract the "default" config of facebook/omnilingual-asr-corpus (all splits)
into .wav files plus a metadata file whose columns match the Hugging Face
Dataset Viewer / Data Studio table for this dataset:

    language | speaker_id | prompt_id | prompt | segment_id | audio |
    duration | raw_text | iso_639_3 | glottocode | iso_15924

The `audio` column is replaced by `file_name`, a path (relative to the
metadata file) to the extracted .wav clip -- everything else is kept as-is,
so the output doubles as a Hugging Face `AudioFolder`-compatible dataset.

Output layout:

    <out_dir>/
      train/
        audio/*.wav
        metadata.csv
        metadata.jsonl
      dev/
        audio/*.wav
        metadata.csv
        metadata.jsonl
      test/
        audio/*.wav
        metadata.csv
        metadata.jsonl

Usage:
    pip install "datasets>=2.19" soundfile tqdm huggingface_hub

    python extract_omnilingual_asr_corpus.py
    python extract_omnilingual_asr_corpus.py --out-dir /my/data --hf-cache-dir /my/cache
    python extract_omnilingual_asr_corpus.py --splits train,dev --limit 200   # smoke test
    python extract_omnilingual_asr_corpus.py --no-streaming                  # faster, needs more disk

Notes:
    - The full "default" config has ~200k (train) + 37k (dev) + 37k (test)
      audio clips. Downloading/extracting all of it can take a long time and
      a large amount of disk space. Use --limit while testing.
    - If the dataset ever requires accepting terms on the Hub, run
      `huggingface-cli login` first (or pass --token) so requests are
      authenticated.
    - Re-running the script skips .wav files that already exist, so it is
      safe to interrupt and resume.
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_ID = "facebook/omnilingual-asr-corpus"
CONFIG_NAME = "default"
ALL_SPLITS = ["train", "dev", "test"]
DEFAULT_OUT_DIR = BASE_DIR / "extracted"
# Kept off $HOME by default (mirrors the convention used elsewhere in this
# directory) but overridable via --hf-cache-dir.
DEFAULT_HF_CACHE_DIR = BASE_DIR / "hf_cache"

# Column order exactly as shown in the Hub dataset viewer, with `audio`
# swapped for `file_name` (relative path to the extracted .wav).
METADATA_COLUMNS = [
    "file_name",
    "language",
    "speaker_id",
    "prompt_id",
    "prompt",
    "segment_id",
    "duration",
    "raw_text",
    "iso_639_3",
    "glottocode",
    "iso_15924",
]


def sanitize(value) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def build_filename(example: dict, index: int) -> str:
    parts = [
        example.get("language"),
        example.get("speaker_id"),
        example.get("prompt_id"),
        example.get("segment_id"),
    ]
    if any(p is None for p in parts):
        return f"{index:08d}.wav"
    return "_".join(sanitize(p) for p in parts) + ".wav"


def write_wav(raw: dict, filepath: Path) -> None:
    """Write the audio bytes as a .wav file, decoding first if needed."""
    data = raw.get("bytes")
    if data and data[:4] == b"RIFF":
        # Already a WAV container -- write the bytes as-is.
        filepath.write_bytes(data)
        return

    import soundfile as sf

    if data:
        samples, sample_rate = sf.read(io.BytesIO(data))
    else:
        samples, sample_rate = sf.read(raw["path"])
    sf.write(filepath, samples, sample_rate)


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

    # Keep the raw encoded bytes instead of decoding to a numpy array --
    # cheaper, and the source clips are already WAV-encoded.
    ds = ds.cast_column("audio", Audio(decode=False))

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
                "language": example.get("language"),
                "speaker_id": example.get("speaker_id"),
                "prompt_id": example.get("prompt_id"),
                "prompt": example.get("prompt"),
                "segment_id": example.get("segment_id"),
                "duration": example.get("duration"),
                "raw_text": example.get("raw_text"),
                "iso_639_3": example.get("iso_639_3"),
                "glottocode": example.get("glottocode"),
                "iso_15924": example.get("iso_15924"),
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
        dtmuFAULT_OUT_DIR,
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
