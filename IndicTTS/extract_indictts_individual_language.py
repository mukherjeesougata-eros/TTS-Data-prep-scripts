#!/usr/bin/env python3
"""
Export SPRINGLab/IndicTTS_Bengali (all configs and splits) to local .wav files
plus a metadata.csv, matching the HF dataset viewer format.

Output layout:
  <output-dir>/IndicTTS_Bengali/<split>/audio/000000.wav
  <output-dir>/IndicTTS_Bengali/<split>/audio/000001.wav
  ...
  <output-dir>/IndicTTS_Bengali/<split>/metadata.csv

metadata.csv columns: file_name,text,gender
  - file_name is relative to the split directory (e.g. "audio/000000.wav")
  - gender is the human-readable label ("female"/"male"), not the raw 0/1 id

Requirements:
  pip install datasets huggingface_hub

Usage:
  python extract_indictts_bengali.py --output-dir /devwork/Sougata/Dataset/TTS_data/IndicTTS/export
  python extract_indictts_bengali.py --output-dir ./export --token hf_xxx
"""

import argparse
import csv
import os
import sys
from pathlib import Path

REPO_ID = "SPRINGLab/IndicTTS_Bengali"


def export_split(repo_id, config, split, output_root, token, streaming):
    from datasets import load_dataset, Audio

    lang_dir_name = repo_id.split("/")[-1]
    split_dir = output_root / lang_dir_name / split
    audio_dir = split_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"==> {repo_id} [{config}/{split}] -> {split_dir}")

    ds = load_dataset(repo_id, config, split=split, token=token, streaming=streaming)
    # decode=False: pull the original wav bytes as-is, no re-encoding/decoding.
    ds = ds.cast_column("audio", Audio(decode=False))

    features = ds.features
    gender_names = None
    if "gender" in features and hasattr(features["gender"], "names"):
        gender_names = features["gender"].names

    metadata_path = split_dir / "metadata.csv"
    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "text", "gender"])

        count = 0
        for idx, example in enumerate(ds):
            audio = example.get("audio") or {}
            audio_bytes = audio.get("bytes")
            if audio_bytes is None:
                print(f"  !! row {idx}: no embedded audio bytes, skipping", file=sys.stderr)
                continue

            src_name = audio.get("path") or ""
            ext = os.path.splitext(src_name)[1] or ".wav"
            file_name = f"audio/{idx:06d}{ext}"
            with open(split_dir / file_name, "wb") as af:
                af.write(audio_bytes)

            gender_val = example.get("gender")
            if gender_names is not None and isinstance(gender_val, int):
                gender_val = gender_names[gender_val]

            writer.writerow([file_name, example.get("text", ""), gender_val])
            count += 1
            if count % 500 == 0:
                print(f"  {count} rows exported...", end="\r")

    print(f"  done: {count} rows -> {metadata_path}" + " " * 10)


def main():
    parser = argparse.ArgumentParser(
        description=f"Export {REPO_ID} to .wav files + metadata.csv.",
    )
    parser.add_argument("--output-dir", default="export", help="Root output directory")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HF token (or set HF_TOKEN env var)")
    parser.add_argument(
        "--no-streaming", action="store_true",
        help="Download full parquet files first instead of streaming row-by-row "
             "(uses more disk for the HF cache, but can be faster/more robust on flaky connections).",
    )
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    from datasets import get_dataset_config_names, get_dataset_split_names

    print(f"Dataset: {REPO_ID}")
    configs = get_dataset_config_names(REPO_ID, token=args.token)
    for config in configs:
        splits = get_dataset_split_names(REPO_ID, config, token=args.token)
        for split in splits:
            try:
                export_split(REPO_ID, config, split, output_root, args.token, streaming=not args.no_streaming)
            except Exception as e:
                print(f"!! Failed on [{config}/{split}]: {e}", file=sys.stderr)
                sys.exit(1)

    print("\nBengali dataset exported successfully.")


if __name__ == "__main__":
    main()
