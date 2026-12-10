#!/usr/bin/env python3
"""
Data preparation for TTS training.

Reads transcripts from the 2nd column of the Marathi line_index.tsv, applies
rule-based hallucination/repetition filtering on that text, and writes a
JSONL manifest with one sample per line:

    {"audio": "...wav", "text": "(Female voice) ...", "dataset_id": 1, "language": "Marathi"}

Audio is fetched from <base>/unzip and matched to its transcript by utterance
id (1st column of line_index.tsv).

This is identical to prepare_Marathi_tts_manifest.py except that each JSONL
record carries an extra "language" field, fixed to "Marathi" for every row.
"""

import argparse
import json
import os
import random
import re
import sys

BASE_DIR = "/workspace/Sougata/dataset_1/TTS_data/Marathi"
WAV_SUBDIR = "unzip"
TSV_NAME = "line_index.tsv"
DEFAULT_OUT = os.path.join(BASE_DIR, "manifest.jsonl")

ACCENT = "Marathi"
LANGUAGE = "Marathi"

# Two orderings; each is used for ~50% of the samples.
# The accent phrase and the gender swap places; "voice" always trails the bracket.
STYLE_PROMPTS = [
    f"({ACCENT} accent, female voice)",
    f"(Female, {ACCENT} accent voice)",
]
DATASET_ID = 1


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


def load_transcripts(tsv_path):
    """utt_id -> transcript, from the 1st and 2nd tab-separated columns."""
    transcripts = {}
    with open(tsv_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                print(f"WARNING: {tsv_path}:{lineno}: fewer than 2 columns, skipped",
                      file=sys.stderr)
                continue
            utt_id = parts[0].strip()
            transcripts[utt_id] = parts[1]
    return transcripts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", default=BASE_DIR,
                    help="Directory holding unzip/ and line_index.tsv")
    ap.add_argument("--out", default=None,
                    help=f"Output manifest (default: <base-dir>/manifest.jsonl)")
    ap.add_argument("--threshold", type=int, default=10,
                    help="Repetition threshold for the hallucination filter (default: 10)")
    ap.add_argument("--seed", type=int, default=1234,
                    help="Seed for the 50/50 style-prompt ordering (default: 1234)")
    ap.add_argument("--rejects", default=None,
                    help="Optional path to dump rejected utterances with reasons")
    args = ap.parse_args()

    base_dir = os.path.abspath(args.base_dir)
    out_path = args.out or os.path.join(base_dir, "manifest.jsonl")
    wav_dir = os.path.join(base_dir, WAV_SUBDIR)
    tsv_path = os.path.join(base_dir, TSV_NAME)

    rejects = []                       # list of (utt_id, reason, text)
    transcripts = load_transcripts(tsv_path)

    kept = []                          # list of (utt_id, audio_path, text)
    n_missing_audio = 0
    n_missing_text = 0

    for utt_id in sorted(transcripts.keys()):
        text = (transcripts[utt_id] or "").strip()
        # collapse any stray whitespace/newlines
        text = re.sub(r"\s+", " ", text)

        if not text:
            n_missing_text += 1
            rejects.append((utt_id, "Empty text", ""))
            continue

        audio_path = os.path.join(wav_dir, utt_id + ".wav")
        if not os.path.isfile(audio_path):
            n_missing_audio += 1
            rejects.append((utt_id, "Missing audio file", text))
            continue

        # 1. rule-based text filtering
        bad, reason = has_hallucination_repetition(text, threshold=args.threshold)
        if bad:
            rejects.append((utt_id, reason, text))
            continue

        kept.append((utt_id, audio_path, text))

    if not kept:
        sys.exit("ERROR: no usable utterances.")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    n_written = 0
    # exactly half the utterances get each ordering, shuffled so the choice
    # does not track the sorted utt_id order
    rng = random.Random(args.seed)
    orders = [i % 2 for i in range(len(kept))]
    rng.shuffle(orders)
    n_by_order = [0, 0]
    with open(out_path, "w", encoding="utf-8") as fout:
        for order, (utt_id, audio_path, text) in zip(orders, kept):
            n_by_order[order] += 1
            sample = {
                "audio": audio_path,
                "text": f"{STYLE_PROMPTS[order]}{text}",    # 3. style prompt prefix, no space
                "dataset_id": DATASET_ID,           # 6. always 1
                "language": LANGUAGE,               # fixed language tag for every row
            }
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
            n_written += 1

    if args.rejects:
        with open(args.rejects, "w", encoding="utf-8") as fr:
            for utt_id, reason, text in rejects:
                fr.write(json.dumps(
                    {"id": utt_id, "reason": reason, "text": text},
                    ensure_ascii=False) + "\n")

    total = len(transcripts)
    n_repetition = len(rejects) - n_missing_text - n_missing_audio
    print(f"Total transcript entries : {total}")
    print(f"Kept (written)           : {n_written}")
    print(f"  - accent-first prompt  : {n_by_order[0]}")
    print(f"  - gender-first prompt  : {n_by_order[1]}")
    print(f"Rejected                 : {len(rejects)}")
    print(f"  - empty text           : {n_missing_text}")
    print(f"  - missing audio        : {n_missing_audio}")
    print(f"  - repetition filter    : {n_repetition}")
    print(f"Manifest written to      : {out_path}")
    if args.rejects:
        print(f"Rejects written to       : {args.rejects}")


if __name__ == "__main__":
    main()
