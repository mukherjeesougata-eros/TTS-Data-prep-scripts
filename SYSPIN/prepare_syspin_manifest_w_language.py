#!/usr/bin/env python3
"""
Data preparation for the IISc SYSPIN TTS corpus.

Builds a JSONL manifest, one sample per line:
    {"audio": "...wav", "text": "(Female speaker, Bengali accent)<transcript>",
     "ref_audio": "...wav", "dataset_id": 6, "language": "Bengali"}

The "language" field is derived from the wav path: the language is encoded in
the speaker-directory component, e.g.
    .../IISc_SYSPINProject_Bengali_Female_Spk001_HC/wav/<utt>.wav  ->  "Bengali"

Source layout (per speaker):
    <root>/IISc_SYSPINProject_{Language}_{Gender}_Spk001_HC/
        IISc_SYSPINProject_{Language}_{Gender}_Spk001_HC_readme.txt
        IISc_SYSPINProject_{Language}_{Gender}_Spk001_HC_Transcripts.json
        wav/<utt_id>.wav
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter

DATASET_ID = 6
ROOT_DEFAULT = "/workspace/Sougata/dataset_1/TTS_data/SYSPIN/IISc_SYSPIN_Data"
SPK_DIR_RE = re.compile(r"^IISc_SYSPINProject_(?P<language>[A-Za-z]+)_(?P<gender>[A-Za-z]+)_Spk\d+_HC$")

# Quote characters stripped from transcripts when --strip-quotes is on (default).
QUOTE_CHARS = '"“”„‟«»'


# --------------------------------------------------------------------------- #
# 1. Rule-based text filtering (verbatim from the spec)
# --------------------------------------------------------------------------- #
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
    # Matches substrings of length >= 2 repeated at least 'threshold' times consecutively
    # Non-greedy match .+? finds the minimal repeating unit
    if re.search(r"(.{2,}?)\1{" + str(threshold) + r",}", text):
        return True, f"Consecutive substring repeated more than {threshold} times"

    return False, ""


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def parse_readme(readme_path):
    """Pull 'Gender' and 'Mother tongue' out of the speaker readme.

    The readme has both a corpus section and a '## Speaker MetaData' section;
    the keys we want live in the latter, e.g.

        Gender: Female
        Mother tongue: Bengali
    """
    fields = {}
    with open(readme_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.match(r"^\s*(Gender|Mother tongue)\s*:\s*(.+?)\s*$", line)
            if m:
                key, val = m.group(1).lower(), m.group(2)
                # first occurrence in the Speaker MetaData block wins
                fields.setdefault(key, val)
    missing = [k for k in ("gender", "mother tongue") if k not in fields]
    if missing:
        raise ValueError(f"{readme_path}: missing field(s) {missing}")
    return fields["gender"], fields["mother tongue"]


def find_one(dirpath, suffix):
    hits = sorted(f for f in os.listdir(dirpath) if f.endswith(suffix))
    if not hits:
        raise FileNotFoundError(f"{dirpath}: no file ending in '{suffix}'")
    return os.path.join(dirpath, hits[0])


def language_from_wav_path(wav_path):
    """Extract the language from a SYSPIN wav path.

    The language is encoded in the speaker-directory component of the path,
    e.g. '.../IISc_SYSPINProject_Bengali_Female_Spk001_HC/wav/<utt>.wav'
    -> 'Bengali'. Works for both absolute and --root-relative paths.
    """
    for part in os.path.normpath(wav_path).split(os.sep):
        m = SPK_DIR_RE.match(part)
        if m:
            return m.group("language")
    raise ValueError(f"cannot determine language from wav path: {wav_path}")


# --------------------------------------------------------------------------- #
# Text handling
# --------------------------------------------------------------------------- #
def clean_transcript(text, strip_quotes=True):
    if not isinstance(text, str):
        return ""
    if strip_quotes:
        text = text.translate({ord(c): None for c in QUOTE_CHARS})
    # collapse whitespace/newlines so one sample stays on one JSONL line
    return re.sub(r"\s+", " ", text).strip()


def build_text(transcript, gender, mother_tongue, accent_first):
    """Prefix the transcript with the speaker descriptor.

    Two orderings are produced so the model does not latch onto a fixed slot
    position for gender vs. accent:
        accent_first=False -> "(Male speaker, Bengali accent)..."
        accent_first=True  -> "(Bengali accent, Male speaker)..."

    No space separates the descriptor from the transcript.
    """
    descriptor = (f"{mother_tongue} accent, {gender} speaker" if accent_first
                  else f"{gender} speaker, {mother_tongue} accent")
    return f"({descriptor}){transcript}"


def descriptor_order_flags(n, rng):
    """A random 50/50 split of n samples between the two descriptor orderings.

    Exactly n // 2 samples get accent-first; the remainder (the extra one when
    n is odd) get gender-first. Shuffled so the ordering does not correlate
    with domain or utterance id, and reproducible under --seed.
    """
    flags = [True] * (n // 2) + [False] * (n - n // 2)
    rng.shuffle(flags)
    return flags


# --------------------------------------------------------------------------- #
# ref_audio assignment
# --------------------------------------------------------------------------- #
def assign_ref_audio(paths, rng):
    """Return refs[i] != paths[i], drawn from the same speaker's wav pool.

    Uses a random rotation of a random permutation: a derangement, so every
    sample gets a distinct reference utterance in O(n) with no rejection loop.
    """
    n = len(paths)
    if n < 2:
        return [None] * n
    order = list(range(n))
    rng.shuffle(order)
    refs = [None] * n
    for pos, idx in enumerate(order):
        refs[idx] = paths[order[(pos + 1) % n]]
    return refs


# --------------------------------------------------------------------------- #
# Per-speaker processing
# --------------------------------------------------------------------------- #
def process_speaker(spk_dir, args, rng, rejects_fh):
    name = os.path.basename(spk_dir.rstrip("/"))
    m = SPK_DIR_RE.match(name)
    if not m:
        return [], Counter()

    language, gender_from_dir = m.group("language"), m.group("gender")
    if args.languages and language.lower() not in args.languages:
        return [], Counter()
    if args.genders and gender_from_dir.lower() not in args.genders:
        return [], Counter()

    stats = Counter()
    gender, mother_tongue = parse_readme(find_one(spk_dir, "_readme.txt"))
    with open(find_one(spk_dir, "_Transcripts.json"), encoding="utf-8") as fh:
        transcripts = json.load(fh).get("Transcripts", {})

    wav_dir = os.path.join(spk_dir, "wav")
    if not os.path.isdir(wav_dir):
        raise FileNotFoundError(f"{spk_dir}: no 'wav/' directory")
    on_disk = {f[:-4] for f in os.listdir(wav_dir) if f.endswith(".wav")}

    kept_ids, kept_paths, kept_transcripts = [], [], []
    for utt_id, entry in transcripts.items():
        stats["total"] += 1

        raw = entry.get("Transcript") if isinstance(entry, dict) else entry
        text = clean_transcript(raw, strip_quotes=args.strip_quotes)

        bad, reason = has_hallucination_repetition(text, threshold=args.threshold)
        if bad:
            stats["filtered_text"] += 1
            if rejects_fh:
                rejects_fh.write(json.dumps(
                    {"utt_id": utt_id, "speaker": name, "reason": reason, "text": text},
                    ensure_ascii=False) + "\n")
            continue

        if utt_id not in on_disk:
            stats["missing_wav"] += 1
            if rejects_fh:
                rejects_fh.write(json.dumps(
                    {"utt_id": utt_id, "speaker": name, "reason": "wav not found"},
                    ensure_ascii=False) + "\n")
            continue

        wav_path = os.path.join(wav_dir, utt_id + ".wav")
        kept_ids.append(utt_id)
        kept_paths.append(os.path.relpath(wav_path, args.root) if args.relative_paths
                          else os.path.abspath(wav_path))
        kept_transcripts.append(text)

    # The 50/50 descriptor split is computed per language+gender group, over the
    # samples that survived filtering -- so each group is balanced on its own.
    flags = descriptor_order_flags(len(kept_transcripts), rng)
    refs = assign_ref_audio(kept_paths, rng)

    records = []
    for audio, transcript, ref, accent_first in zip(kept_paths, kept_transcripts, refs, flags):
        if ref is None:  # fewer than 2 usable clips -> no valid reference
            stats["no_ref"] += 1
            continue
        records.append({"audio": audio,
                        "text": build_text(transcript, gender, mother_tongue, accent_first),
                        "ref_audio": ref,
                        "dataset_id": DATASET_ID,
                        "language": language_from_wav_path(audio)})
        stats["accent_first" if accent_first else "gender_first"] += 1
    stats["kept"] = len(records)

    print(f"  {name:<52} total={stats['total']:>6}  "
          f"filtered={stats['filtered_text']:>5}  missing_wav={stats['missing_wav']:>5}  "
          f"kept={stats['kept']:>6}  "
          f"(gender-first={stats['gender_first']}, accent-first={stats['accent_first']})  "
          f"[{gender}, {mother_tongue}]", flush=True)
    return records, stats


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT_DEFAULT, help="IISc_SYSPIN_Data directory")
    ap.add_argument("--out", default="syspin_manifest.jsonl", help="output JSONL manifest")
    ap.add_argument("--threshold", type=int, default=10,
                    help="repetition threshold for the hallucination filter (default: 10)")
    ap.add_argument("--seed", type=int, default=1234, help="RNG seed for ref_audio pairing")
    ap.add_argument("--languages", nargs="*", default=None,
                    help="restrict to these languages (e.g. Bengali Hindi); default: all")
    ap.add_argument("--genders", nargs="*", default=None,
                    help="restrict to these genders (Male / Female); default: both")
    ap.add_argument("--relative-paths", action="store_true",
                    help="write audio paths relative to --root instead of absolute")
    ap.add_argument("--no-strip-quotes", dest="strip_quotes", action="store_false",
                    help='keep " and typographic quote characters in the transcript')
    ap.add_argument("--rejects", default=None,
                    help="optional JSONL file logging every filtered-out utterance")
    ap.add_argument("--shuffle", action="store_true",
                    help="shuffle the final manifest across speakers")
    args = ap.parse_args()

    args.languages = {s.lower() for s in args.languages} if args.languages else None
    args.genders = {s.lower() for s in args.genders} if args.genders else None
    if not os.path.isdir(args.root):
        sys.exit(f"error: --root not found: {args.root}")

    rng = random.Random(args.seed)
    spk_dirs = sorted(os.path.join(args.root, d) for d in os.listdir(args.root)
                      if SPK_DIR_RE.match(d) and os.path.isdir(os.path.join(args.root, d)))
    if not spk_dirs:
        sys.exit(f"error: no speaker directories under {args.root}")

    print(f"Scanning {len(spk_dirs)} speaker directories under {args.root}")
    all_records, totals = [], Counter()
    rejects_fh = open(args.rejects, "w", encoding="utf-8") if args.rejects else None
    try:
        for spk_dir in spk_dirs:
            records, stats = process_speaker(spk_dir, args, rng, rejects_fh)
            all_records.extend(records)
            totals.update(stats)
    finally:
        if rejects_fh:
            rejects_fh.close()

    if args.shuffle:
        rng.shuffle(all_records)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("-" * 100)
    print(f"total transcripts : {totals['total']}")
    print(f"filtered (text)   : {totals['filtered_text']}")
    print(f"missing wav       : {totals['missing_wav']}")
    print(f"no ref available  : {totals['no_ref']}")
    print(f"  gender-first    : {totals['gender_first']}  "
          f"'({{Gender}} speaker, {{Mother tongue}} accent)'")
    print(f"  accent-first    : {totals['accent_first']}  "
          f"'({{Mother tongue}} accent, {{Gender}} speaker)'")
    print(f"written           : {len(all_records)}  ->  {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
