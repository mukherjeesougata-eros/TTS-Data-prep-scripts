#!/usr/bin/env python3
"""
Extract every subset (config) and every split of adiren7/darija_speech_to_text
(https://huggingface.co/datasets/adiren7/darija_speech_to_text) into .wav files
plus a metadata file that mirrors the columns shown in the HF dataset viewer:
audio, text, start_time, end_time.

Output layout (under --output-dir):
    <config>/<split>/
        wavs/000000.wav, 000001.wav, ...
        metadata.csv   (and metadata.jsonl)   # file_name,text,start_time,end_time

Requires: datasets, tqdm (both already available in the `tts_data` conda env)
and the `ffmpeg` binary on PATH (used to decode the source mp3 bytes to wav).
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

# The team-wide HF_HOME (/workspace/hf-cache) sits on a network mount that
# rejects the rename/chmod calls `datasets` issues after downloading, causing
# hard failures ("Too many open files" / "Operation not permitted") when it
# finalizes a cached dataset directory. Point the cache at a local, fully
# writable directory instead, before `datasets` is imported.
_LOCAL_HF_CACHE = Path(__file__).resolve().parent / ".hf_cache"
os.environ["HF_HOME"] = str(_LOCAL_HF_CACHE)

from datasets import Audio, get_dataset_config_names, get_dataset_split_names, load_dataset
from tqdm import tqdm

DATASET_NAME = "adiren7/darija_speech_to_text"
TARGET_SAMPLE_RATE = 16000


def decode_to_wav(mp3_bytes: bytes, out_path: Path) -> None:
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "mp3", "-i", "-",
            "-ar", str(TARGET_SAMPLE_RATE), "-ac", "1", "-sample_fmt", "s16",
            "-f", "wav", str(out_path),
        ],
        input=mp3_bytes,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}: {proc.stderr.decode(errors='ignore')}")


def extract_split(config: str, split: str, output_dir: Path) -> None:
    split_dir = output_dir / config / split
    wav_dir = split_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{config}/{split}] loading dataset...")
    ds = load_dataset(DATASET_NAME, config, split=split)
    ds = ds.cast_column("audio", Audio(decode=False))

    csv_path = split_dir / "metadata.csv"
    jsonl_path = split_dir / "metadata.jsonl"

    num_digits = max(6, len(str(len(ds) - 1)))

    with csv_path.open("w", newline="", encoding="utf-8") as csv_f, \
         jsonl_path.open("w", encoding="utf-8") as jsonl_f:
        writer = csv.writer(csv_f)
        writer.writerow(["file_name", "text", "start_time", "end_time"])

        for idx, row in enumerate(tqdm(ds, desc=f"[{config}/{split}] extracting", unit="clip")):
            file_name = f"{idx:0{num_digits}d}.wav"
            wav_path = wav_dir / file_name
            rel_file_name = f"wavs/{file_name}"

            if not wav_path.exists():
                decode_to_wav(row["audio"]["bytes"], wav_path)

            writer.writerow([rel_file_name, row["text"], row["start_time"], row["end_time"]])
            jsonl_f.write(json.dumps({
                "file_name": rel_file_name,
                "text": row["text"],
                "start_time": row["start_time"],
                "end_time": row["end_time"],
            }, ensure_ascii=False) + "\n")

    print(f"[{config}/{split}] done: {len(ds)} clips -> {wav_dir}")
    print(f"[{config}/{split}] metadata: {csv_path}, {jsonl_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory to write <config>/<split>/wavs and metadata files into (default: this script's directory)",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Which subsets/configs to extract (default: all configs reported by the dataset)",
    )
    args = parser.parse_args()

    if subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0:
        sys.exit("ffmpeg not found on PATH; install it before running this script.")

    configs = args.configs or get_dataset_config_names(DATASET_NAME)
    print(f"Subsets to extract: {configs}")

    for config in configs:
        splits = get_dataset_split_names(DATASET_NAME, config)
        print(f"[{config}] splits: {splits}")
        for split in splits:
            extract_split(config, split, args.output_dir)


if __name__ == "__main__":
    main()
