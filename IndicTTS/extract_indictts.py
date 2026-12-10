#!/usr/bin/env python3
"""
Export every language dataset in the SPRINGLab/indictts-datasets Hugging Face
collection (https://huggingface.co/collections/SPRINGLab/indictts-datasets)
to local .wav files plus a metadata.csv per split, matching the columns shown
in the HF dataset viewer / Data Studio (file_name / text / gender).

Output layout:
  <output-dir>/<LanguageRepoName>/<split>/audio/000000.wav
  <output-dir>/<LanguageRepoName>/<split>/audio/000001.wav
  ...
  <output-dir>/<LanguageRepoName>/<split>/metadata.csv

metadata.csv columns: file_name,text,gender
  - file_name is relative to the split directory (e.g. "audio/000000.wav")
  - gender is the human-readable label ("female"/"male"), not the raw 0/1 id

This layout is also a valid Hugging Face "audiofolder" dataset, so any split
can be reloaded later with:
  datasets.load_dataset("audiofolder", data_dir="<output-dir>/<lang>/<split>")

Requirements:
  pip install datasets huggingface_hub requests

Usage:
  python extract_indictts.py --output-dir /devwork/Sougata/Dataset/TTS_data/IndicTTS/export
  python extract_indictts.py --output-dir ./export --languages IndicTTS-Hindi IndicTTS_Tamil
  python extract_indictts.py --output-dir ./export --token hf_xxx
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import requests

COLLECTION_SLUG = "SPRINGLab/indictts-datasets"
HF_COLLECTION_API_URL = f"https://huggingface.co/api/collections/{COLLECTION_SLUG}"


def list_collection_datasets(token=None):
    """Return the list of dataset repo ids (e.g. 'SPRINGLab/IndicTTS-Hindi')
    currently in the collection, fetched live from the HF API."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    resp = requests.get(HF_COLLECTION_API_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return [item["id"] for item in data["items"] if item.get("type") == "dataset"]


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


def export_dataset(repo_id, output_root, token, streaming):
    from datasets import get_dataset_config_names, get_dataset_split_names

    configs = get_dataset_config_names(repo_id, token=token)
    for config in configs:
        splits = get_dataset_split_names(repo_id, config, token=token)
        for split in splits:
            export_split(repo_id, config, split, output_root, token, streaming)


def main():
    parser = argparse.ArgumentParser(
        description="Export all splits of all languages in the SPRINGLab/indictts-datasets "
                     "HF collection to .wav files + metadata.csv.",
    )
    parser.add_argument("--output-dir", default="export", help="Root output directory")
    parser.add_argument(
        "--languages", nargs="*", default=None,
        help="Optional subset of dataset repo ids or short names "
             "(e.g. IndicTTS-Hindi IndicTTS_Tamil) to export. Default: all datasets in the collection.",
    )
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HF token (or set HF_TOKEN env var)")
    parser.add_argument(
        "--no-streaming", action="store_true",
        help="Download full parquet files first instead of streaming row-by-row "
             "(uses more disk for the HF cache, but can be faster/more robust on flaky connections).",
    )
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    all_datasets = list_collection_datasets(args.token)
    if args.languages:
        wanted = set(args.languages)
        all_datasets = [d for d in all_datasets if d in wanted or d.split("/")[-1] in wanted]
        if not all_datasets:
            print("No datasets matched --languages filter.", file=sys.stderr)
            sys.exit(1)

    print(f"Found {len(all_datasets)} dataset(s) to export:")
    for d in all_datasets:
        print(f"  - {d}")
    print()

    failures = []
    for repo_id in all_datasets:
        try:
            export_dataset(repo_id, output_root, args.token, streaming=not args.no_streaming)
        except Exception as e:
            print(f"!! Failed on {repo_id}: {e}", file=sys.stderr)
            failures.append(repo_id)

    if failures:
        print(f"\nCompleted with {len(failures)} failure(s): {failures}", file=sys.stderr)
        sys.exit(1)
    print("\nAll datasets exported successfully.")


if __name__ == "__main__":
    main()
