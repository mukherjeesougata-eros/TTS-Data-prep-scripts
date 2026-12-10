#!/usr/bin/env python3
"""
Data preparation for TTS training -- SPICOR2 Gujarati (all genders).

For each {Gender} speaker directory:

    <BASE>/IISc_SPICORProject_Gujarati_{Gender}_Spk001_HC/
        wav/                                                       <- audio
        IISc_SPICORProject_Gujarati_{Gender}_Spk001_HC_Transcripts.json

it reads the "Transcript" field (keyed by the audio filename stem, no .wav),
applies rule-based hallucination/repetition filtering, and writes a JSONL
manifest with one sample per line:

    {"audio": "...wav", "text": "...", "ref_audio": "...wav", "dataset_id": 0}

The "text" field is prefixed (no separating space) by a descriptor built from
three components -- "{Gender} speaker", "studio quality", "Gujarati accent" --
in all 3! = 6 orders, with the word "voice" always closing the descriptor.
Within each gender the 6 orders are spread evenly, so each covers ~n/6 of that
gender's samples.

"ref_audio" is always another audio file from the SAME gender's wav directory,
never the sample's own audio.
"""

import argparse
import itertools
import json
import os
import random
import re
import sys
from collections import Counter

BASE_DIR = "/workspace/Sougata/dataset_1/TTS_data/SPICOR2"
DIR_TEMPLATE = "IISc_SPICORProject_Gujarati_{gender}_Spk001_HC"
JSON_TEMPLATE = "IISc_SPICORProject_Gujarati_{gender}_Spk001_HC_Transcripts.json"
DEFAULT_GENDERS = ["Female", "Male"]
DEFAULT_OUT = os.path.join(BASE_DIR, "manifest.jsonl")

# Permuted as fixed units; "{gender} speaker" is filled in per speaker.
DESCRIPTOR_PARTS = ("{gender} speaker", "studio quality", "Gujarati accent")
# "voice" is not permuted -- it always closes the descriptor.
DESCRIPTOR_SUFFIX = "voice"

DATASET_ID = 0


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


def descriptor_orders(gender):
    """All 6 descriptor strings for this gender, e.g.
    "(Female speaker, studio quality, Gujarati accent voice)"."""
    parts = tuple(p.format(gender=gender) for p in DESCRIPTOR_PARTS)
    return ["(" + ", ".join(perm) + " " + DESCRIPTOR_SUFFIX + ")"
            for perm in itertools.permutations(parts)]


def assign_descriptor_orders(n, seed, shuffle=True):
    """
    n order-indices, balanced across the 6 orders (counts differ by at most 1
    when n is not divisible by 6).

    i % 6 gives the exact balance; shuffling then decorrelates the choice from
    the sorted utterance order (grouped by domain) without disturbing it.
    """
    idx = [i % 6 for i in range(n)]
    if shuffle:
        random.Random(seed).shuffle(idx)
    return idx


def load_transcripts(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Transcripts are keyed by the audio filename stem (no .wav extension)
    return data.get("Transcripts", data)


def collect_gender(gender, base_dir, threshold):
    """Returns (kept, rejects, counts) for one gender.
    kept: list of (utt_id, audio_path, text)."""
    spk_dir = os.path.join(base_dir, DIR_TEMPLATE.format(gender=gender))
    wav_dir = os.path.abspath(os.path.join(spk_dir, "wav"))
    json_path = os.path.join(spk_dir, JSON_TEMPLATE.format(gender=gender))

    if not os.path.isdir(wav_dir):
        sys.exit(f"ERROR: wav directory not found for {gender}: {wav_dir}")
    if not os.path.isfile(json_path):
        sys.exit(f"ERROR: transcript JSON not found for {gender}: {json_path}")

    transcripts = load_transcripts(json_path)
    kept, rejects = [], []
    counts = Counter()

    for utt_id in sorted(transcripts.keys()):
        entry = transcripts[utt_id]

        # "Transcript" field, as a plain string (no surrounding quotes)
        text = entry.get("Transcript", "") if isinstance(entry, dict) else entry
        text = (text or "").strip()
        # collapse any stray whitespace/newlines
        text = re.sub(r"\s+", " ", text)

        if not text:
            counts["empty"] += 1
            rejects.append((gender, utt_id, "Empty text", ""))
            continue

        audio_path = os.path.join(wav_dir, utt_id + ".wav")
        if not os.path.isfile(audio_path):
            counts["missing_audio"] += 1
            rejects.append((gender, utt_id, "Missing audio file", text))
            continue

        # 1. rule-based text filtering
        bad, reason = has_hallucination_repetition(text, threshold=threshold)
        if bad:
            counts["repetition"] += 1
            rejects.append((gender, utt_id, reason, text))
            continue

        kept.append((utt_id, audio_path, text))

    counts["total"] = len(transcripts)
    return kept, rejects, counts


def build_samples(gender, kept, seed, shuffle_descriptors=True):
    """Turns one gender's kept list into manifest dicts."""
    n = len(kept)
    if n < 2:
        sys.exit(f"ERROR: only {n} usable utterance(s) for {gender}; "
                 "need at least 2 to assign ref_audio.")

    orders = descriptor_orders(gender)
    # Own RNG streams so the two assignments stay independent and reproducible.
    rng = random.Random(seed)
    order_idx = assign_descriptor_orders(n, seed + 1, shuffle=shuffle_descriptors)

    samples, order_counts = [], Counter()
    for i, (utt_id, audio_path, text) in enumerate(kept):
        # 5. ref_audio: another audio from the SAME gender's wav dir.
        # Draw from n-1 slots and shift past i -> never the sample's own audio.
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        ref_audio = kept[j][1]

        descriptor = orders[order_idx[i]]
        order_counts[descriptor] += 1

        samples.append({
            "audio": audio_path,
            "text": f"{descriptor}{text}",   # 3. descriptor prefix, no separating space
            "ref_audio": ref_audio,
            "dataset_id": DATASET_ID,        # 6. always 0
        })
    return samples, order_counts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", default=BASE_DIR)
    ap.add_argument("--genders", nargs="+", default=DEFAULT_GENDERS,
                    help="Gender folder names to process (default: Female Male)")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="Combined manifest path")
    ap.add_argument("--split-by-gender", action="store_true",
                    help="Also write one manifest per gender next to --out "
                         "(e.g. manifest.Female.jsonl)")
    ap.add_argument("--threshold", type=int, default=10,
                    help="Repetition threshold for the hallucination filter (default: 10)")
    ap.add_argument("--seed", type=int, default=1234,
                    help="Seed for reproducible ref_audio and descriptor-order selection")
    ap.add_argument("--no-shuffle-descriptors", action="store_true",
                    help="Assign the 6 descriptor orders cyclically instead of "
                         "shuffling the balanced assignment")
    ap.add_argument("--shuffle-output", action="store_true",
                    help="Interleave genders by shuffling the final manifest lines")
    ap.add_argument("--rejects", default=None,
                    help="Optional path to dump rejected utterances with reasons")
    args = ap.parse_args()

    all_samples, all_rejects = [], []
    per_gender_counts, per_gender_orders = {}, {}

    for g_i, gender in enumerate(args.genders):
        kept, rejects, counts = collect_gender(gender, args.base_dir, args.threshold)
        # Offset the seed per gender so the two speakers don't share a draw sequence.
        samples, order_counts = build_samples(
            gender, kept, args.seed + 1000 * g_i,
            shuffle_descriptors=not args.no_shuffle_descriptors,
        )

        per_gender_counts[gender] = (counts, len(kept))
        per_gender_orders[gender] = order_counts
        all_rejects.extend(rejects)

        if args.split_by_gender:
            root, ext = os.path.splitext(os.path.abspath(args.out))
            g_out = f"{root}.{gender}{ext or '.jsonl'}"
            os.makedirs(os.path.dirname(g_out) or ".", exist_ok=True)
            with open(g_out, "w", encoding="utf-8") as fg:
                for s in samples:
                    fg.write(json.dumps(s, ensure_ascii=False) + "\n")
            print(f"[{gender}] per-gender manifest -> {g_out}")

        all_samples.extend(samples)

    if args.shuffle_output:
        random.Random(args.seed + 7).shuffle(all_samples)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fout:
        for s in all_samples:
            fout.write(json.dumps(s, ensure_ascii=False) + "\n")

    if args.rejects:
        with open(args.rejects, "w", encoding="utf-8") as fr:
            for gender, utt_id, reason, text in all_rejects:
                fr.write(json.dumps(
                    {"gender": gender, "id": utt_id, "reason": reason, "text": text},
                    ensure_ascii=False) + "\n")

    # ---- summary ----
    for gender in args.genders:
        counts, n_kept = per_gender_counts[gender]
        print(f"\n[{gender}]")
        print(f"  Total transcript entries : {counts['total']}")
        print(f"  Kept                     : {n_kept}")
        print(f"  Rejected                 : {counts['total'] - n_kept}")
        print(f"    - empty text           : {counts['empty']}")
        print(f"    - missing audio        : {counts['missing_audio']}")
        print(f"    - repetition filter    : {counts['repetition']}")
        print(f"  Descriptor distribution (target ~{n_kept // 6} each):")
        for descriptor, c in sorted(per_gender_orders[gender].items()):
            print(f"    {c:>6}  {descriptor}")

    print(f"\nTOTAL samples written    : {len(all_samples)}")
    print(f"Manifest written to      : {args.out}")
    if args.rejects:
        print(f"Rejects written to       : {args.rejects}")


if __name__ == "__main__":
    main()
