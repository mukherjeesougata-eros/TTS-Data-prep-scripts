#!/usr/bin/env python3
"""
Data preparation for TTS training (Bengali, Bangladeshi + Indian accents).

Reads transcripts from the 2nd column of <dir>/line_index.tsv for both accent
directories, applies rule-based hallucination/repetition filtering on that text,
and writes a single JSONL manifest with one sample per line:

    {"audio": "...wav", "text": "(Bangladeshi accent)...", "dataset_id": 2}

Audio comes from <dir>/wavs. Transcripts from the bd tree are prefixed with
"(Bangladeshi accent)" and those from the in tree with "(Indian bengali accent)". The
descriptor is prepended directly, with no separating space.

Note the two indexes are not formatted identically: bd stores bare utterance ids
("ban_00737_00012222450") while in stores filenames
("bin_0834_0030520634.wav"), so the .wav suffix is normalised away before the
audio path is built.
"""

import argparse
import json
import os
import re
import sys

BD_DIR = "/workspace/Sougata/dataset_1/TTS_data/Bengali/bd"
IN_DIR = "/workspace/Sougata/dataset_1/TTS_data/Bengali/in"
OUT_PATH = "/workspace/Sougata/VoxCPM2/data/Bengali.jsonl"

WAV_SUBDIR = "wavs"
TSV_NAME = "line_index.tsv"

BD_STYLE_PROMPT = "(Bangladeshi accent)"
IN_STYLE_PROMPT = "(Indian bengali accent)"
DATASET_ID = 2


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
    """utt_id -> transcript, from the 1st and 2nd tab-separated columns.

    The utt_id is normalised to a bare stem so bd (bare ids) and in (filenames)
    can be handled by the same downstream code.
    """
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
            if utt_id.lower().endswith(".wav"):
                utt_id = utt_id[:-4]
            if utt_id in transcripts:
                print(f"WARNING: {tsv_path}:{lineno}: duplicate id {utt_id}, skipped",
                      file=sys.stderr)
                continue
            transcripts[utt_id] = parts[1]
    return transcripts


def collect(base_dir, style_prompt, threshold, rejects):
    """Filter one accent directory. Returns (kept, n_entries, n_empty, n_missing).

    kept is a list of (utt_id, audio_path, tagged_text).
    Rejected utterances are appended to the shared `rejects` list.
    """
    base_dir = os.path.abspath(base_dir)
    wav_dir = os.path.join(base_dir, WAV_SUBDIR)
    tsv_path = os.path.join(base_dir, TSV_NAME)

    transcripts = load_transcripts(tsv_path)

    kept = []
    n_empty = 0
    n_missing_audio = 0

    for utt_id in sorted(transcripts.keys()):
        text = (transcripts[utt_id] or "").strip()
        # collapse any stray whitespace/newlines
        text = re.sub(r"\s+", " ", text)

        if not text:
            n_empty += 1
            rejects.append((utt_id, "Empty text", ""))
            continue

        audio_path = os.path.join(wav_dir, utt_id + ".wav")
        if not os.path.isfile(audio_path):
            n_missing_audio += 1
            rejects.append((utt_id, "Missing audio file", text))
            continue

        # 1. rule-based text filtering
        bad, reason = has_hallucination_repetition(text, threshold=threshold)
        if bad:
            rejects.append((utt_id, reason, text))
            continue

        # 3. accent prompt prefix, per source directory
        kept.append((utt_id, audio_path, f"{style_prompt}{text}"))

    return kept, len(transcripts), n_empty, n_missing_audio


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bd-dir", default=BD_DIR,
                    help="Bangladeshi-accent dir holding wavs/ and line_index.tsv")
    ap.add_argument("--in-dir", default=IN_DIR,
                    help="Indian-accent dir holding wavs/ and line_index.tsv")
    ap.add_argument("--out", default=OUT_PATH,
                    help=f"Output manifest (default: {OUT_PATH})")
    ap.add_argument("--threshold", type=int, default=10,
                    help="Repetition threshold for the hallucination filter (default: 10)")
    ap.add_argument("--rejects", default=None,
                    help="Optional path to dump rejected utterances with reasons")
    args = ap.parse_args()

    rejects = []                       # list of (utt_id, reason, text)
    totals = {"entries": 0, "empty": 0, "missing": 0}
    kept = []                          # list of (utt_id, audio_path, tagged_text)
    per_source = []                    # list of (label, n_kept)

    for label, base_dir, style_prompt in (
        ("bd (Bangladeshi accent)", args.bd_dir, BD_STYLE_PROMPT),
        ("in (Indian bengali accent)", args.in_dir, IN_STYLE_PROMPT),
    ):
        part, n_entries, n_empty, n_missing = collect(
            base_dir, style_prompt, args.threshold, rejects)
        kept.extend(part)
        per_source.append((label, len(part)))
        totals["entries"] += n_entries
        totals["empty"] += n_empty
        totals["missing"] += n_missing

    if not kept:
        sys.exit("ERROR: no usable utterances.")

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n_written = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for utt_id, audio_path, text in kept:
            sample = {
                "audio": audio_path,                # 4. audio from the matching tree
                "text": text,                       # 3. accent prompt prefix
                "dataset_id": DATASET_ID,           # 5. always 2
            }
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
            n_written += 1

    if args.rejects:
        with open(args.rejects, "w", encoding="utf-8") as fr:
            for utt_id, reason, text in rejects:
                fr.write(json.dumps({"id": utt_id, "reason": reason, "text": text},
                                    ensure_ascii=False) + "\n")

    print(f"Total transcript entries : {totals['entries']}")
    for label, n in per_source:
        print(f"  - {label:<22}: {n}")
    print(f"Kept (written)           : {n_written}")
    print(f"Rejected                 : {len(rejects)}")
    print(f"  - empty text           : {totals['empty']}")
    print(f"  - missing audio        : {totals['missing']}")
    print(f"  - repetition filter    : {len(rejects) - totals['empty'] - totals['missing']}")
    print(f"Manifest written to      : {out_path}")
    if args.rejects:
        print(f"Rejects written to       : {args.rejects}")


if __name__ == "__main__":
    main()
