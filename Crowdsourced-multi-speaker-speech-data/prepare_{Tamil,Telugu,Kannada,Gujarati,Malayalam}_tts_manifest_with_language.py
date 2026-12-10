#!/usr/bin/env python3
"""
Data preparation for TTS training.

Reads transcripts from the 2nd column of the Tamil line_index_male.tsv /
line_index_female.tsv files, applies rule-based hallucination/repetition
filtering on that text, and writes a JSONL manifest with one sample per line:

    {"audio": "...wav", "text": "...", "dataset_id": 1, "language": "..."}

Male utterances take their audio from <base>/male and their transcripts from
line_index_male.tsv; female utterances take theirs from <base>/female and
line_index_female.tsv.

This is identical to prepare_{Tamil,Telugu,Kannada,Gujarati,Malayalam}_tts_manifest.py
except that each JSONL record carries an extra "language" field, whose value is
supplied on the command line via --language and is the same for every row.
"""

import argparse
import json
import os
import random
import re
import sys

BASE_DIR = "/workspace/Sougata/dataset_1/TTS_data/Malayalam"
DEFAULT_OUT = os.path.join(BASE_DIR, "manifest.jsonl")

ACCENT = "Malayalam"

# Two orderings; each is used for ~50% of the samples of every gender.
# The accent phrase and the gender swap places; "voice" always trails the bracket.
STYLE_PROMPTS = [
    "(" + ACCENT + " accent, {gender} voice)",
    "({gender}, " + ACCENT + " accent voice)",
]
DATASET_ID = 1

# gender -> (audio subdir, line-index filename)
SPLITS = [
    ("male", "male", "line_index_male.tsv"),
    ("female", "female", "line_index_female.tsv"),
]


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


def resolve_subdir(base_dir, name):
    """Path of <base_dir>/<name>, matching the directory name case-insensitively.

    Some of these archives extract as female/, others as Female/.
    """
    direct = os.path.join(base_dir, name)
    if os.path.isdir(direct):
        return direct
    try:
        for entry in os.listdir(base_dir):
            if entry.lower() == name.lower() and os.path.isdir(os.path.join(base_dir, entry)):
                return os.path.join(base_dir, entry)
    except OSError:
        pass
    return direct


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True,
                    help="Value written into the 'language' field of every record")
    ap.add_argument("--base-dir", default=BASE_DIR,
                    help="Directory holding male/, female/ and the line_index_*.tsv files")
    ap.add_argument("--out", default=None,
                    help=f"Output manifest (default: <base-dir>/manifest.jsonl)")
    ap.add_argument("--threshold", type=int, default=10,
                    help="Repetition threshold for the hallucination filter (default: 10)")
    ap.add_argument("--seed", type=int, default=1234,
                    help="Seed for the 50/50 style-prompt ordering (default: 1234)")
    ap.add_argument("--rejects", default=None,
                    help="Optional path to dump rejected utterances with reasons")
    args = ap.parse_args()

    language = args.language
    base_dir = os.path.abspath(args.base_dir)
    out_path = args.out or os.path.join(base_dir, "manifest.jsonl")

    rng = random.Random(args.seed)
    rejects = []                       # list of (gender, utt_id, reason, text)
    per_gender = {}                    # gender -> list of (utt_id, audio_path, text)
    stats = {}                         # gender -> counters

    for gender, subdir, tsv_name in SPLITS:
        wav_dir = resolve_subdir(base_dir, subdir)
        tsv_path = os.path.join(base_dir, tsv_name)
        transcripts = load_transcripts(tsv_path)

        kept = []
        n_missing_audio = 0
        n_missing_text = 0

        for utt_id in sorted(transcripts.keys()):
            text = (transcripts[utt_id] or "").strip()
            # collapse any stray whitespace/newlines
            text = re.sub(r"\s+", " ", text)

            if not text:
                n_missing_text += 1
                rejects.append((gender, utt_id, "Empty text", ""))
                continue

            audio_path = os.path.join(wav_dir, utt_id + ".wav")
            if not os.path.isfile(audio_path):
                n_missing_audio += 1
                rejects.append((gender, utt_id, "Missing audio file", text))
                continue

            # 1. rule-based text filtering
            bad, reason = has_hallucination_repetition(text, threshold=args.threshold)
            if bad:
                rejects.append((gender, utt_id, reason, text))
                continue

            kept.append((utt_id, audio_path, text))

        if not kept:
            sys.exit(f"ERROR: no usable {gender} utterances found.")

        per_gender[gender] = kept
        stats[gender] = {
            "total": len(transcripts),
            "kept": len(kept),
            "empty": n_missing_text,
            "missing_audio": n_missing_audio,
        }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    n_written = 0
    n_by_order = [0, 0]
    with open(out_path, "w", encoding="utf-8") as fout:
        for gender, _subdir, _tsv in SPLITS:
            kept = per_gender[gender]
            # exactly half of this gender's utterances get each ordering,
            # shuffled so the choice does not track the sorted utt_id order
            orders = [i % 2 for i in range(len(kept))]
            rng.shuffle(orders)
            for order, (utt_id, audio_path, text) in zip(orders, kept):
                prompt = STYLE_PROMPTS[order].format(gender=gender)
                n_by_order[order] += 1
                sample = {
                    "audio": audio_path,
                    "text": f"{prompt}{text}",    # 3. style prompt prefix, no space
                    "dataset_id": DATASET_ID,     # 6. always 1
                    "language": language,         # from --language, same for every row
                }
                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                n_written += 1

    if args.rejects:
        with open(args.rejects, "w", encoding="utf-8") as fr:
            for gender, utt_id, reason, text in rejects:
                fr.write(json.dumps(
                    {"gender": gender, "id": utt_id, "reason": reason, "text": text},
                    ensure_ascii=False) + "\n")

    total = sum(s["total"] for s in stats.values())
    n_empty = sum(s["empty"] for s in stats.values())
    n_missing = sum(s["missing_audio"] for s in stats.values())
    for gender, _s, _t in SPLITS:
        s = stats[gender]
        print(f"{gender:<6} entries={s['total']:<6} kept={s['kept']:<6} "
              f"empty={s['empty']:<4} missing_audio={s['missing_audio']}")
    print(f"Total transcript entries : {total}")
    print(f"Kept (written)           : {n_written}")
    print(f"  - accent-first prompt  : {n_by_order[0]}")
    print(f"  - gender-first prompt  : {n_by_order[1]}")
    print(f"Rejected                 : {len(rejects)}")
    print(f"  - empty text           : {n_empty}")
    print(f"  - missing audio        : {n_missing}")
    print(f"  - repetition filter    : {len(rejects) - n_empty - n_missing}")
    print(f"Language field           : {language}")
    print(f"Manifest written to      : {out_path}")
    if args.rejects:
        print(f"Rejects written to       : {args.rejects}")


if __name__ == "__main__":
    main()
