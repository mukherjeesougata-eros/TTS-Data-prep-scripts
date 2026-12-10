#!/usr/bin/env python3
"""
Build a separate TTS training manifest (JSONL) per split from the extracted
ai4bharat/Rasa "default" config metadata.csv files (as produced by
extract_rasa_default_corpus.py), for every split under --data-root
(default: train and test).

Pipeline, run independently per split:
  1. Rule-based hallucination/repetition filtering on each row's transcript
     (has_hallucination_repetition below) -- rows that fail are dropped
     entirely, both as a manifest sample and as a ref_audio candidate.
  2. Every surviving transcript is prefixed with a descriptor built from its
     row's language/gender/style. The descriptor is a full permutation of
     its base components -- none of which carry the word "voice" themselves
     -- with "voice" appended once, unconditionally, as the fixed last word
     of the whole parenthetical (whichever component the ordering happens to
     put last, "voice" follows it):
       - If the row's style is one of the six Ekman emotions (HAPPY, ANGER,
         SAD, FEAR, DISGUST, SURPRISE), there are 4 base components:
         {language} accent / studio quality / {emotion} tone / {gender}
         speaker. All 4! = 24 orderings of these 4 are cycled evenly (1/24
         each) within every (language, gender) group, e.g.
         "(Assamese accent, studio quality, Happy tone, Male speaker voice)"
         or "(Male speaker, studio quality, Assamese accent, Happy tone voice)".
       - Otherwise (style is a non-emotion label like WIKI/CONV/NEWS/...),
         there are 3 base components: {language} accent / studio quality /
         {gender} speaker. All 3! = 6 orderings are cycled evenly (1/6 each)
         within the group, e.g. "(Assamese accent, studio quality, Male
         speaker voice)" or "(Male speaker, studio quality, Assamese accent
         voice)".
  3. ref_audio is a different row's .wav from the *same* (language, gender)
     group as the sample's own audio (irrespective of style/emotion).
  4. dataset_id is always 4.

Expected input layout (per split):
  <data-root>/<split>/metadata.csv   columns: filename, text, language,
                                      gender, style, duration, wav_path, file_name
  <data-root>/<split>/audio/*.wav

Output: one <split>_manifest.jsonl per split, written under --output-dir,
each with one JSON object per line --
  {"audio": "<abs path>/FILENAME.wav",
   "text": "(<descriptor>)<transcript>",
   "ref_audio": "<abs path>/OTHER_FILENAME.wav",
   "dataset_id": 4}

Usage:
  python prepare_rasa_manifest.py
  python prepare_rasa_manifest.py --output-dir /path/to/manifests
  python prepare_rasa_manifest.py --data-root /path/to/extracted --splits train test --output-dir /path/to/manifests
  python prepare_rasa_manifest.py --splits train --seed 42
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

DEFAULT_DATA_ROOT = Path("/workspace/Sougata/dataset_1/TTS_data/Rasa_1/extracted")
DEFAULT_SPLITS = ["train", "test"]
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_ROOT
DATASET_ID = 4
REPETITION_THRESHOLD = 10

# style -> natural-language emotion adjective, for the 6 Ekman emotions this
# dataset labels via the "style" column. Any other style value (WIKI, CONV,
# NEWS, BOOK, PROPER NOUN, INDIC, ALEXA, BB, DIGI, UMANG, SANGRAH, ...) is not
# an emotion and gets no emotion phrase.
EMOTION_STYLE_MAP = {
    "HAPPY": "Happy",
    "ANGER": "Angry",
    "SAD": "Sad",
    "FEAR": "Fearful",
    "DISGUST": "Disgusted",
    "SURPRISE": "Surprised",
}

# Base descriptor components, keyed by role letter. None of these carry the
# word "voice" -- it is appended separately, once, after the whole ordered
# sequence is joined (see render_descriptor), so it is always the fixed last
# word of the descriptor no matter which role the ordering puts last.
_ROLE_TEXT = {
    "L": "{language} accent",
    "Q": "studio quality",
    "G": "{gender} speaker",
    "E": "{emotion} tone",
}

# Every ordering of the base roles, cycled evenly within each (language,
# gender) group: 3! = 6 orderings when no emotion phrase is present, 4! = 24
# when one is.
ORDERINGS_NO_EMOTION = list(itertools.permutations(["L", "Q", "G"]))
ORDERINGS_WITH_EMOTION = list(itertools.permutations(["L", "Q", "G", "E"]))


def render_descriptor(ordering, language, gender, emotion=None):
    parts = [_ROLE_TEXT[role].format(language=language, gender=gender, emotion=emotion) for role in ordering]
    # "voice" is fixed as the literal last word of the descriptor -- appended
    # once, after joining the already-permuted components, never baked into
    # any individual component's own text.
    return f"({', '.join(parts)} voice)"


def has_hallucination_repetition(text, threshold=10):
    """
    Detects excessive character or word repetition (typical Whisper hallucination behavior).
    """
    if not text:
        return True, "Empty text"

    # 1. Detect consecutive single character repetition (e.g., "aaaaa...")
    if re.search(r"(.)\1{" + str(threshold) + r",}", text):
        return True, f"Consecutive single character repeated more than {threshold} times"

    # 2. Detect consecutive substring repetition (e.g., "yuyuyuyu...", "There you go, there you go...")
    # Matches substrings of length >=2 repeated at least 'threshold' times consecutively
    # Non-greedy match .+? finds the minimal repeating unit
    if re.search(r"(.{2,}?)\1{" + str(threshold) + r",}", text):
        return True, f"Consecutive substring repeated more than {threshold} times"

    return False, ""


def build_manifest(rows, audio_dir: Path, existing_files: set, seed: int, threshold: int):
    clean = []
    n_dropped_text = 0
    n_dropped_missing_audio = 0

    for row in rows:
        is_bad, _reason = has_hallucination_repetition(row.get("text", ""), threshold=threshold)
        if is_bad:
            n_dropped_text += 1
            continue
        if f"{row['filename']}.wav" not in existing_files:
            n_dropped_missing_audio += 1
            continue
        clean.append(row)

    groups = defaultdict(list)
    for row in clean:
        groups[(row["language"], row["gender"])].append(row)

    rng = random.Random(seed)
    manifest_rows = []
    n_skipped_singleton_group = 0

    for (language, gender), group_rows in groups.items():
        if len(group_rows) < 2:
            n_skipped_singleton_group += len(group_rows)
            continue

        shuffled = group_rows[:]
        rng.shuffle(shuffled)
        n = len(shuffled)

        # Separate counters for the "has emotion" / "no emotion" buckets, so
        # each cycles evenly through its own set of orderings independently.
        bucket_counters = defaultdict(int)

        for i, row in enumerate(shuffled):
            emotion = EMOTION_STYLE_MAP.get((row.get("style") or "").strip().upper())
            orderings = ORDERINGS_WITH_EMOTION if emotion else ORDERINGS_NO_EMOTION

            idx = bucket_counters[emotion is not None]
            bucket_counters[emotion is not None] += 1
            ordering = orderings[idx % len(orderings)]

            prefix = render_descriptor(ordering, language, gender, emotion)
            text = f"{prefix}{row['text'].strip()}"

            # Pair each row with a different row in the same shuffled group
            # (cyclic offset-by-1) -- O(1) per row, guaranteed != self.
            ref_row = shuffled[(i + 1) % n]

            manifest_rows.append(
                {
                    "audio": str(audio_dir / f"{row['filename']}.wav"),
                    "text": text,
                    "ref_audio": str(audio_dir / f"{ref_row['filename']}.wav"),
                    "dataset_id": DATASET_ID,
                }
            )

    return manifest_rows, n_dropped_text, n_dropped_missing_audio, n_skipped_singleton_group


def process_split(data_root: Path, split: str, seed: int, threshold: int) -> list:
    """Build this split's manifest rows in memory (does not write to disk)."""
    split_dir = data_root / split
    metadata_csv = split_dir / "metadata.csv"
    audio_dir = split_dir / "audio"

    print(f"\n=== {split} ===")
    print(f"Reading metadata: {metadata_csv}")
    with open(metadata_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"  {len(rows)} rows")

    print(f"Listing audio dir: {audio_dir}")
    existing_files = set(os.listdir(audio_dir))
    print(f"  {len(existing_files)} .wav files found")

    manifest_rows, n_dropped_text, n_dropped_missing_audio, n_skipped_singleton = build_manifest(
        rows, audio_dir, existing_files, seed=seed, threshold=threshold
    )

    print(f"Dropped (hallucination/repetition text): {n_dropped_text}")
    print(f"Dropped (missing .wav file): {n_dropped_missing_audio}")
    print(f"Skipped (only 1 clean sample in its language+gender group, no ref_audio possible): {n_skipped_singleton}")
    print(f"Manifest rows for this split: {len(manifest_rows)}")

    return manifest_rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help=f"Directory containing <split>/metadata.csv and <split>/audio/ (default: {DEFAULT_DATA_ROOT})")
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS, help=f"Splits to process (default: {DEFAULT_SPLITS})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help=f"Directory to write <split>_manifest.jsonl into, one per split (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for template cycling shuffle + ref_audio pairing")
    parser.add_argument("--threshold", type=int, default=REPETITION_THRESHOLD, help="Repetition threshold passed to has_hallucination_repetition")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for split in args.splits:
        rows = process_split(args.data_root, split, seed=args.seed, threshold=args.threshold)

        output_path = args.output_dir / f"{split}_manifest.jsonl"
        with open(output_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Manifest rows written: {len(rows)} -> {output_path}")

        total += len(rows)

    print(f"\nTotal manifest rows written (all splits): {total}")


if __name__ == "__main__":
    main()
