#!/usr/bin/env python3
"""
Prepare a JSONL manifest from all IndicTTS language datasets.
Same as prepare_indictts_manifest.py but adds a "language" field to every entry.

The language value is derived from the directory the .wav file was fetched from:
  IndicTTS-Hindi  -> "Hindi"
  IndicTTS_Tamil  -> "Tamil"

Output JSONL fields per line:
  {
    "audio":      "<abs_path_to_wav>",
    "text":       "(<lang> accent, studio quality, professional <gender> speaker voice)<transcript>",
    "ref_audio":  "<abs_path_different_same-gender_wav>",
    "dataset_id": 3,
    "language":   "<language>"
  }

Usage:
  python prepare_indictts_manifest_with_lang.py
  python prepare_indictts_manifest_with_lang.py --output /path/to/manifest.jsonl
  python prepare_indictts_manifest_with_lang.py --threshold 5 --seed 42
"""

import argparse
import csv
import itertools
import json
import os
import random
import re
import sys
from pathlib import Path

# ─── paths ────────────────────────────────────────────────────────────────────

BASE_DIR = Path("/workspace/Sougata/dataset_1/TTS_data/IndicTTS")
DEFAULT_OUTPUT = Path("/devwork/Sougata/Dataset/TTS_data/IndicTTS/indictts_manifest_with_lang.jsonl")

# ─── hallucination / repetition filter ────────────────────────────────────────

def has_hallucination_repetition(text, threshold=10):
    """
    Detects excessive character or word repetition (typical Whisper hallucination
    behavior).
    """
    if not text:
        return True, "Empty text"

    # 1. Consecutive single character repetition (e.g., "aaaaa...")
    if re.search(r"(.)\1{" + str(threshold) + r",}", text):
        return True, f"Consecutive single character repeated more than {threshold} times"

    # 2. Consecutive substring repetition (e.g., "yuyuyuyu...", "There you go, there you go...")
    if re.search(r"(.{2,}?)\1{" + str(threshold) + r",}", text):
        return True, f"Consecutive substring repeated more than {threshold} times"

    return False, ""

# ─── helpers ──────────────────────────────────────────────────────────────────

def extract_language_name(dir_name: str) -> str:
    """
    'IndicTTS-Hindi'  -> 'Hindi'
    'IndicTTS_Tamil'  -> 'Tamil'
    Works for both hyphen (Hindi) and underscore (all other languages) patterns.
    """
    m = re.match(r"IndicTTS[-_](.+)$", dir_name)
    return m.group(1) if m else dir_name


def discover_language_dirs(base: Path):
    """Return sorted list of (dir_path, language_name) for every IndicTTS language."""
    dirs = []
    for p in sorted(base.iterdir()):
        if p.is_dir() and re.match(r"IndicTTS[-_].+", p.name):
            dirs.append((p, extract_language_name(p.name)))
    return dirs


def load_split(lang_dir: Path, split: str = "train"):
    """
    Read metadata.csv from lang_dir/split/ and return a list of dicts.
    Absolute audio path = lang_dir / split / file_name (file_name is relative in CSV).
    """
    split_dir = lang_dir / split
    meta_path = split_dir / "metadata.csv"
    if not meta_path.is_file():
        return []

    rows = []
    with open(meta_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "abs_path": str((split_dir / row["file_name"]).resolve()),
                "text":     row["text"].strip(),
                "gender":   row["gender"].strip().lower(),
            })
    return rows

# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build a JSONL TTS training manifest (with language field) from all IndicTTS datasets."
    )
    parser.add_argument("--base-dir",  default=str(BASE_DIR),       help="Root IndicTTS directory")
    parser.add_argument("--output",    default=str(DEFAULT_OUTPUT),  help="Output .jsonl path")
    parser.add_argument("--threshold", type=int, default=10,         help="Repetition threshold for hallucination filter")
    parser.add_argument("--seed",      type=int, default=42,         help="Random seed for ref_audio selection")
    parser.add_argument("--split",     default="train",              help="Dataset split to process (default: train)")
    args = parser.parse_args()

    random.seed(args.seed)
    base = Path(args.base_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    lang_dirs = discover_language_dirs(base)
    if not lang_dirs:
        print(f"No IndicTTS language directories found under {base}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(lang_dirs)} language(s): {[l for _, l in lang_dirs]}")

    total_written = 0
    total_filtered = 0

    with open(output, "w", encoding="utf-8") as out_f:

        for lang_dir, language in lang_dirs:
            rows = load_split(lang_dir, args.split)
            if not rows:
                print(f"  [{language}] No metadata found, skipping.")
                continue

            # ── apply text filter ───────────────────────────────────────────
            valid_rows = []
            lang_filtered = 0
            for row in rows:
                flagged, _ = has_hallucination_repetition(row["text"], args.threshold)
                if flagged:
                    lang_filtered += 1
                else:
                    valid_rows.append(row)

            # ── build per-gender pools for ref_audio selection ──────────────
            gender_pools = {}
            for row in valid_rows:
                gender_pools.setdefault(row["gender"], []).append(row["abs_path"])

            # Shuffle each pool once so sequential ref picks are varied
            for pool in gender_pools.values():
                random.shuffle(pool)

            # ── precompute all 6 descriptor orderings per gender ────────────
            # 3 base parts (no "voice" yet); "voice" is appended to whichever lands last.
            # 3! = 6 permutations assigned round-robin within each (language, gender) group.
            descriptor_orderings = {}
            for gender in gender_pools:
                parts = [f"{language} accent", "studio quality", f"professional {gender} speaker"]
                orderings = []
                for perm in itertools.permutations(parts):
                    perm_list = list(perm)
                    perm_list[-1] += " voice"                                    # "voice" always last
                    perm_list[0] = perm_list[0][0].upper() + perm_list[0][1:]   # capitalise first letter
                    orderings.append("(" + ", ".join(perm_list) + ")")
                descriptor_orderings[gender] = orderings

            ordering_counters = {}  # gender -> running index for round-robin

            # ── emit JSONL lines ────────────────────────────────────────────
            lang_written = 0
            skipped_no_ref = 0
            for row in valid_rows:
                gender = row["gender"]
                pool = gender_pools.get(gender, [])

                other_pool = [p for p in pool if p != row["abs_path"]]
                if not other_pool:
                    skipped_no_ref += 1
                    continue

                ref_audio = random.choice(other_pool)

                idx = ordering_counters.get(gender, 0)
                tag = descriptor_orderings[gender][idx % 6]
                ordering_counters[gender] = idx + 1

                entry = {
                    "audio":      row["abs_path"],
                    "text":       f"{tag}{row['text']}",
                    "ref_audio":  ref_audio,
                    "dataset_id": 3,
                    "language":   language,
                }
                out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                lang_written += 1

            total_written  += lang_written
            total_filtered += lang_filtered
            print(
                f"  [{language:>12}]  total={len(rows):>6}  filtered={lang_filtered:>5}"
                f"  no_ref_skipped={skipped_no_ref:>3}  written={lang_written:>6}"
            )

    print(f"\nDone. Total written: {total_written}  |  Total filtered: {total_filtered}")
    print(f"Manifest: {output}")


if __name__ == "__main__":
    main()
