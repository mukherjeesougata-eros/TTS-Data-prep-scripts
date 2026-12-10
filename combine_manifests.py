#!/usr/bin/env python3
"""
Combine the VoxCPM training manifests into a single shuffled JSONL.

Concatenates every input manifest, keeps `ref_audio` on exactly `--ratio` of
the output lines (dropping the key from the rest), and writes the result in
random order so samples from one corpus are not clustered together.

Samples that never had a `ref_audio` are always part of the "without" group --
the key is never fabricated.
"""

import argparse
import glob
import json
import os
import random
import re
import sys

DATA_DIR = "/workspace/Sougata/VoxCPM2/data"

DEFAULT_INPUTS = [
    #os.path.join(DATA_DIR, "Crowdsourced-multi-speaker-speech-data/*.jsonl"),
    #os.path.join(DATA_DIR, "IndicTTS/indictts_manifest.jsonl"),
    os.path.join(DATA_DIR, "IndicVoices-R/IndicVoices-R_test.jsonl"),
    os.path.join(DATA_DIR, "Rasa/test_manifest.jsonl"),
    #os.path.join(DATA_DIR, "SPICOR2/SPICOR2.jsonl"),
    #os.path.join(DATA_DIR, "SYSPIN/syspin_manifest.jsonl"),
    #os.path.join(DATA_DIR, "Bengali.jsonl"),
    #os.path.join(DATA_DIR, "Nepali.jsonl"),
]

REF_KEY = "ref_audio"
LANG_KEY = "language_id"

# Rasa uses 3-letter codes where the other corpora spell the language out;
# without this the same language would be counted as two.
LANG_ALIASES = {
    "ASM": "Assamese", "BEN": "Bengali", "BRX": "Bodo", "DOI": "Dogri",
    "GUJ": "Gujarati", "HIN": "Hindi", "KAN": "Kannada", "KAS": "Kashmiri",
    "KOK": "Konkani", "MAI": "Maithili", "MAL": "Malayalam", "MAR": "Marathi",
    "MNI": "Manipuri", "NEP": "Nepali", "ORI": "Odia", "PAN": "Punjabi",
    "SAN": "Sanskrit", "SAT": "Santali", "SND": "Sindhi", "TAM": "Tamil",
    "TEL": "Telugu", "URD": "Urdu",
}

# First rule that matches wins; group 1 is the language token.
LANG_RULES = [
    re.compile(r"/TTS_data/IndicVoices-R/([^/]+)/"),
    re.compile(r"/TTS_data/IndicTTS/IndicTTS[-_]([^/]+)/"),
    re.compile(r"/TTS_data/SYSPIN/[^/]+/IISc_SYSPINProject_([A-Za-z]+)_"),
    re.compile(r"/TTS_data/SPICOR2/IISc_SPICORProject_([A-Za-z]+)_"),
    re.compile(r"/TTS_data/Rasa_1/extracted/[^/]+/audio/([A-Z]{3})_"),
    re.compile(r"/TTS_data/(Tamil|Telugu|Kannada|Gujarati|Malayalam|Marathi|Bengali|Nepali)/"),
]


def detect_language(audio_path):
    """Language name from the audio path, or None when no rule matches."""
    for rule in LANG_RULES:
        m = rule.search(audio_path)
        if m:
            tok = m.group(1)
            return LANG_ALIASES.get(tok, tok)
    return None


def expand(patterns):
    """Expand globs, keep non-glob paths as given, preserve order, drop dupes."""
    paths = []
    for pat in patterns:
        hits = sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat]
        if not hits:
            print(f"WARNING: no match for {pat}", file=sys.stderr)
        for h in hits:
            if h not in paths:
                paths.append(h)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", default=DEFAULT_INPUTS,
                    help="Input manifests (globs allowed). Defaults to the eight standard paths.")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--ratio", type=float, default=0.5,
                    help="Fraction of output lines that keep ref_audio (default: 0.5)")
    ap.add_argument("--seed", type=int, default=1234,
                    help="Seed for reproducible selection and shuffling (default: 1234)")
    ap.add_argument("--no-shuffle", dest="shuffle", action="store_false",
                    help="Write in input order instead of shuffling (default: shuffle)")
    ap.add_argument("--no-language-id", dest="language_id", action="store_false",
                    help="Do not add a language_id column (default: add it)")
    args = ap.parse_args()

    if not 0.0 <= args.ratio <= 1.0:
        sys.exit(f"ERROR: --ratio must be between 0 and 1, got {args.ratio}")

    paths = expand(args.inputs)
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        sys.exit("ERROR: missing input file(s):\n  " + "\n  ".join(missing))
    if not paths:
        sys.exit("ERROR: no input files.")

    rng = random.Random(args.seed)

    # ---------------- read every manifest ---------------------------------- #
    # Lines are kept as raw JSON text; only the ones that lose ref_audio get
    # re-serialised later, so most lines are never rebuilt.
    lines = []
    eligible = []          # indices of lines carrying a usable ref_audio
    per_file = []          # (path, n_lines, n_with_ref)
    lang_counts = {}       # language_id -> sample count
    n_bad = 0
    n_nolang = 0

    for path in paths:
        n, n_ref = 0, 0
        with open(path, "r", encoding="utf-8") as f:
            for lineno, raw in enumerate(f, 1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as e:
                    n_bad += 1
                    print(f"WARNING: {path}:{lineno}: bad JSON, skipped ({e})", file=sys.stderr)
                    continue
                changed = False
                if args.language_id:
                    lang = detect_language(obj.get("audio", ""))
                    if lang is None:
                        n_nolang += 1
                    else:
                        obj[LANG_KEY] = lang
                        lang_counts[lang] = lang_counts.get(lang, 0) + 1
                        changed = True
                if obj.get(REF_KEY):
                    eligible.append(len(lines))
                    n_ref += 1
                elif REF_KEY in obj:
                    del obj[REF_KEY]              # present but null/empty
                    changed = True
                if changed:
                    raw = json.dumps(obj, ensure_ascii=False)
                lines.append(raw)
                n += 1
                n_ref = n_ref
        per_file.append((path, n, n_ref))

    n_total = len(lines)
    if n_total == 0:
        sys.exit("ERROR: no usable lines found in the inputs.")

    # ---------------- choose which lines keep ref_audio -------------------- #
    target = round(n_total * args.ratio)
    if target > len(eligible):
        print(f"WARNING: only {len(eligible)} line(s) carry {REF_KEY}, but {target} "
              f"are needed for ratio={args.ratio}. Keeping all of them "
              f"({100.0 * len(eligible) / n_total:.2f}% instead of "
              f"{100.0 * args.ratio:.2f}%).", file=sys.stderr)
        target = len(eligible)

    keep = set(rng.sample(eligible, target))
    n_dropped = 0
    for i in eligible:
        if i not in keep:
            obj = json.loads(lines[i])
            del obj[REF_KEY]
            lines[i] = json.dumps(obj, ensure_ascii=False)
            n_dropped += 1
    n_kept = len(keep)
    del eligible, keep

    # ---------------- shuffle and write ------------------------------------ #
    if args.shuffle:
        rng.shuffle(lines)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fout:
        fout.write("\n".join(lines))
        fout.write("\n")

    # ---------------- report ----------------------------------------------- #
    print("Inputs:")
    for path, n, n_ref in per_file:
        print(f"  {os.path.relpath(path, DATA_DIR):<45} {n:>9} lines  ref_audio={n_ref}")
    print()
    print(f"Total lines written      : {n_total}")
    print(f"  with ref_audio         : {n_kept:>9}  ({100.0 * n_kept / n_total:.2f}%)")
    print(f"  without ref_audio      : {n_total - n_kept:>9}  "
          f"({100.0 * (n_total - n_kept) / n_total:.2f}%)")
    print(f"ref_audio dropped        : {n_dropped}")
    print(f"Order                    : {'shuffled (seed %d)' % args.seed if args.shuffle else 'input order'}")
    if args.language_id:
        print(f"Languages tagged         : {len(lang_counts)}")
        for lang in sorted(lang_counts, key=lambda k: -lang_counts[k]):
            print(f"    {lang:<16} {lang_counts[lang]:>9}")
        if n_nolang:
            print(f"  unmatched (no {LANG_KEY}) : {n_nolang}")
    if n_bad:
        print(f"Malformed lines skipped  : {n_bad}")
    print(f"Output                   : {args.out}")


if __name__ == "__main__":
    main()
