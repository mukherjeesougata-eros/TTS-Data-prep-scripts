#!/usr/bin/env python3
"""
Build a JSONL training manifest from the extracted IndicVoices-R corpus.

Identical to prepare_indicvoices_r_manifest.py, but every JSON object also
carries a "language" field whose value is taken from the audio path: for
.../IndicVoices-R/Assamese/train/wavs/x.wav the language is "Assamese".

Reads <data-root>/<language>/<split>/metadata.csv for every language and split,
drops transcripts that look like Whisper-style hallucinations, prefixes each
transcript with a speaker descriptor, pairs each sample with another utterance
from the same speaker, and writes one manifest per split into the --out
directory as IndicVoices-R_<split>.jsonl (e.g. IndicVoices-R_train.jsonl and
IndicVoices-R_test.jsonl), with one JSON object per line:

  {"audio": "...Assamese/train/wavs/x.wav", "text": "(male speaker, 30-45 year, spontaneous voice)...",
   "ref_audio": "...wavs/y.wav", "language": "Assamese", "dataset_id": 5}

The descriptor's three parts are emitted in all 6 orderings, distributed evenly
within each (gender, age_group, voice) group. "voice" comes from the scenario
column: Extempore -> "spontaneous voice", Read -> "read speech".

ref_audio is another wav from the same speaker within the same language+split
(never the sample itself, and never across splits, to avoid train/test leakage).
Speakers with only one surviving utterance get no ref_audio key at all.

Usage:
  python prepare_indicvoices_r_manifest_with_language.py
  python prepare_indicvoices_r_manifest_with_language.py --languages Assamese Hindi --splits train
  python prepare_indicvoices_r_manifest_with_language.py --check-audio
  python prepare_indicvoices_r_manifest_with_language.py --out /my/custom/dir/
  python prepare_indicvoices_r_manifest_with_language.py --out /my/dir/ --name MyManifest
  python prepare_indicvoices_r_manifest_with_language.py --out /my/dir/MyManifest.jsonl
"""

import argparse
import csv
import itertools
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATA_ROOT = "/workspace/Sougata/dataset_1/TTS_data/IndicVoices-R"
OUT_DIR = "/workspace/Sougata/VoxCPM/data/IndicVoices-R"
MANIFEST_NAME = "IndicVoices-R"
DATASET_ID = 5

VOICE_BY_SCENARIO = {"Extempore": "spontaneous voice", "Read": "read speech"}

csv.field_size_limit(10**9)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger("prepare_indicvoices_r_manifest_with_language")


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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=DATA_ROOT, help="Root of the extracted corpus")
    p.add_argument("--out", default=OUT_DIR,
                   help="Destination directory, or a full <dir>/<name>.jsonl path. Manifests are written "
                        "as <name>_<split>.jsonl; if --out ends in .jsonl its stem becomes <name>.")
    p.add_argument("--name", default=MANIFEST_NAME,
                   help=f"Base name of the output manifests, i.e. <name>_<split>.jsonl (default: {MANIFEST_NAME}). "
                        "Overrides the stem taken from --out. A trailing '.jsonl' is stripped.")
    p.add_argument("--languages", nargs="+", default=None, help="Languages to include (default: every directory found)")
    p.add_argument("--splits", nargs="+", default=["train", "test"], help="Splits to include")
    p.add_argument("--threshold", type=int, default=10, help="Repetition threshold for the hallucination filter")
    p.add_argument("--check-audio", action="store_true",
                   help="Verify each wav exists before emitting it (slow on bucket mounts)")
    return p.parse_args()


def describe(gender, age_group, scenario):
    """The three descriptor parts, in canonical order."""
    return (
        f"{gender.strip().lower()} speaker",
        f"{age_group.strip()} year",
        VOICE_BY_SCENARIO.get(scenario.strip(), "spontaneous voice"),
    )


def language_from_audio(audio_path, data_root):
    """Language is the first path component under the data root, i.e. the
    <language> in <data-root>/<language>/<split>/wavs/<file>.wav."""
    return Path(audio_path).relative_to(data_root).parts[0]


def load_split(data_root, language, split, threshold, check_audio, stats):
    """Return the surviving rows of one language/split, annotated with absolute paths."""
    split_dir = Path(data_root) / language / split
    metadata_path = split_dir / "metadata.csv"
    if not metadata_path.exists():
        log.warning("%s/%s: no metadata.csv, skipping", language, split)
        return []

    kept = []
    with open(metadata_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stats["rows_read"] += 1
            text = (row.get("text") or "").strip()

            bad, reason = has_hallucination_repetition(text, threshold)
            if bad:
                stats["filtered"] += 1
                stats[f"filtered: {reason}"] += 1
                continue

            wav_path = split_dir / row["file_name"]
            if check_audio and not wav_path.exists():
                stats["missing_audio"] += 1
                continue

            kept.append({
                "audio": str(wav_path),
                "text": text,
                "language": language_from_audio(wav_path, data_root),
                "speaker_id": row["speaker_id"],
                "parts": describe(row["gender"], row["age_group"], row["scenario"]),
            })

    log.info("%s/%s: %d rows kept", language, split, len(kept))
    return kept


def assign_refs(rows, stats):
    """Give each row a ref_audio from the same speaker, rotating through that
    speaker's files so no row references itself."""
    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker_id"]].append(row)

    for speaker_rows in by_speaker.values():
        if len(speaker_rows) < 2:
            stats["no_ref_audio"] += 1
            continue
        paths = [r["audio"] for r in speaker_rows]
        for i, row in enumerate(speaker_rows):
            row["ref_audio"] = paths[(i + 1) % len(paths)]


def assign_prefixes(rows):
    """Spread the 6 orderings of the descriptor evenly within each distinct
    (gender, age_group, voice) group."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["parts"]].append(row)

    counts = Counter()
    for parts, group_rows in groups.items():
        orderings = list(itertools.permutations(parts))
        for i, row in enumerate(group_rows):
            ordering = orderings[i % len(orderings)]
            row["text"] = f"({', '.join(ordering)}){row['text']}"
            counts[ordering] += 1
    return counts


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    if not data_root.is_dir():
        log.error("Data root does not exist: %s", data_root)
        sys.exit(1)

    languages = args.languages or sorted(d.name for d in data_root.iterdir() if d.is_dir())
    log.info("Languages (%d): %s", len(languages), languages)

    stats = Counter()
    rows_by_split = defaultdict(list)
    for language in languages:
        for split in args.splits:
            split_rows = load_split(data_root, language, split, args.threshold, args.check_audio, stats)
            # Refs are assigned per language+split so a reference never crosses splits.
            assign_refs(split_rows, stats)
            rows_by_split[split].extend(split_rows)

    if not any(rows_by_split.values()):
        log.error("No rows survived; nothing written.")
        sys.exit(1)

    # --out may be a directory, or a full <dir>/<name>.jsonl path. In the latter
    # case its stem is the manifest base name (unless --name was given explicitly).
    out_arg = Path(args.out)
    if out_arg.suffix == ".jsonl":
        out_dir = out_arg.parent
        manifest_name = args.name if args.name != MANIFEST_NAME else out_arg.stem
    else:
        out_dir = out_arg
        manifest_name = args.name[:-len(".jsonl")] if args.name.endswith(".jsonl") else args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Rows read      : %d", stats["rows_read"])
    log.info("Filtered out   : %d", stats["filtered"])
    for key in sorted(k for k in stats if k.startswith("filtered: ")):
        log.info("    %-58s %d", key[len("filtered: "):], stats[key])
    if args.check_audio:
        log.info("Missing audio  : %d", stats["missing_audio"])
    log.info("Without ref    : %d speakers had a single utterance", stats["no_ref_audio"])

    for split in args.splits:
        rows = rows_by_split[split]
        if not rows:
            continue
        # Balanced independently per split, so each manifest stands on its own.
        ordering_counts = assign_prefixes(rows)
        split_path = out_dir / f"{manifest_name}_{split}.jsonl"

        with open(split_path, "w", encoding="utf-8") as f:
            for row in rows:
                record = {"audio": row["audio"], "text": row["text"]}
                if "ref_audio" in row:
                    record["ref_audio"] = row["ref_audio"]
                record["language"] = row["language"]
                record["dataset_id"] = DATASET_ID
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        log.info("Written        : %d -> %s", len(rows), split_path)
        for ordering, n in sorted(ordering_counts.items(), key=lambda kv: -kv[1])[:6]:
            log.info("    %-64s %d", ", ".join(ordering), n)


if __name__ == "__main__":
    main()
