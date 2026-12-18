#!/usr/bin/env python3
"""
Offline language-level resampling for VoxCPM2 training (Eq. 2).

Produces an upsampled copy of a training manifest so low-resource languages are
repeated r_i times, WITHOUT modifying any existing script. The existing trainer
(`train_voxcpm_finetune.py`) then trains on the new manifest unchanged -- just
point a config's `train_manifest` at the output file.

    r_i = max(1, round( (D_max / D_i) ** (1 - beta) ))                     (Eq. 2)

Pipeline:
    1. read the input JSONL,
    2. assign each line a language (from the audio path, or an existing field),
    3. compute D_i per language,
    4. compute r_i (Eq. 2 -- core imported from compute_repetition_factors.py),
    5. write each original line r_i times, shuffled.

The OUTPUT SCHEMA IS IDENTICAL to the input (lines are repeated verbatim), so it
is a drop-in replacement -- no new columns, no risk to the dataloader.

------------------------------------------------------------------------------
Where D_i comes from (choose one; default is the fast, no-audio option)
------------------------------------------------------------------------------
  (default)              D_i = number of samples of language i   (a proxy for
                         duration; needs no audio reads, runs in seconds)
  --duration-field KEY   D_i = sum of that numeric field per language
                         (use when the manifest already carries e.g. "duration")
  --durations FILE       D_i read directly from a JSON {lang: D_i} or CSV;
                         overrides the computed values (paper-exact durations)

------------------------------------------------------------------------------
Hyperparameters (customizable, per the paper)
------------------------------------------------------------------------------
  --beta 0.8             smoothing in [0,1]  (1.0 = no change, 0.0 = uniform)
  --dmax VALUE           override D_max (default: max D_i)
  --max-repetition 0     cap on any r_i (0 = uncapped)

------------------------------------------------------------------------------
Examples
------------------------------------------------------------------------------
  # count-proxy D_i, paper beta, write the resampled manifest
  python prepare_resampled_manifest.py \
      --in  /workspace/Sougata/VoxCPM/data/train.jsonl \
      --out /workspace/Sougata/VoxCPM/data/train_resampled_b0.8.jsonl \
      --beta 0.8

  # duration-weighted D_i from a real per-language duration JSON, beta 0.5
  python prepare_resampled_manifest.py \
      --in train.jsonl --out train_resampled_b0.5.jsonl \
      --durations lang_durations.json --beta 0.5
"""

import argparse
import json
import os
import random
import re
import sys

# Import Eq. 2 from the sibling utility (created alongside this script); this is
# NOT an existing project file, so nothing existing is modified or depended on.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute_repetition_factors import (  # noqa: E402
    compute_factors, load_durations_file,
)

# Rasa uses 3-letter codes; the other corpora spell the language out. Without
# this the same language would be split in two and its D_i understated.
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
    for rule in LANG_RULES:
        m = rule.search(audio_path)
        if m:
            tok = m.group(1)
            return LANG_ALIASES.get(tok, tok)
    return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--in", dest="inp", required=True, help="input training JSONL")
    ap.add_argument("--out", required=True, help="output (resampled) JSONL")
    ap.add_argument("--beta", type=float, default=0.8, help="smoothing (default 0.8)")
    ap.add_argument("--dmax", type=float, default=None, help="override D_max")
    ap.add_argument("--max-repetition", type=int, default=0, help="cap on r_i (0=uncapped)")
    ap.add_argument("--lang-key", default=None,
                    help="use this manifest field as the language instead of the audio path")
    ap.add_argument("--audio-key", default="audio", help="audio path field (default: audio)")
    ap.add_argument("--duration-field", default=None,
                    help="sum this numeric field per language for D_i (else sample count)")
    ap.add_argument("--durations", default=None,
                    help="JSON/CSV of per-language D_i; overrides computed D_i")
    ap.add_argument("--seed", type=int, default=1234, help="shuffle seed")
    args = ap.parse_args()

    if not os.path.isfile(args.inp):
        sys.exit(f"ERROR: input not found: {args.inp}")

    # ---- pass 1: read lines, tag language, accumulate D_i ------------------ #
    raw_lines = []          # (raw_json_text, language)
    di_counts = {}          # language -> count
    di_dur = {}             # language -> summed duration-field
    n_nolang = 0
    with open(args.inp, encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if args.lang_key:
                lang = obj.get(args.lang_key)
            else:
                lang = detect_language(obj.get(args.audio_key, ""))
            if lang is None:
                n_nolang += 1
                lang = "__unknown__"
            raw_lines.append((raw, lang))
            di_counts[lang] = di_counts.get(lang, 0) + 1
            if args.duration_field is not None:
                v = obj.get(args.duration_field)
                if v is not None:
                    di_dur[lang] = di_dur.get(lang, 0.0) + float(v)

    if not raw_lines:
        sys.exit("ERROR: no usable lines in the input manifest")

    # ---- decide D_i -------------------------------------------------------- #
    if args.durations:
        durations = load_durations_file(args.durations)
        di_source = f"file {args.durations}"
    elif args.duration_field is not None:
        durations = di_dur
        di_source = f"sum of '{args.duration_field}' per language"
    else:
        durations = {k: float(v) for k, v in di_counts.items()}
        di_source = "sample count per language (proxy)"

    # ---- Eq. 2 ------------------------------------------------------------- #
    factors, d_max = compute_factors(
        durations, beta=args.beta, dmax=args.dmax, max_repetition=args.max_repetition
    )

    # ---- report ------------------------------------------------------------ #
    print(f"input            : {args.inp}")
    print(f"lines in         : {len(raw_lines)}")
    print(f"languages        : {len(di_counts)}"
          + (f"  ({n_nolang} line(s) unmatched -> '__unknown__')" if n_nolang else ""))
    print(f"D_i source       : {di_source}")
    print(f"beta             : {args.beta}")
    print(f"D_max            : {d_max:.6g}"
          + ("  (given)" if args.dmax is not None else "  (= max D_i)"))
    print(f"max_repetition   : {args.max_repetition or 'uncapped'}")
    print(f"{'language':<18}{'count':>10}{'D_i':>16}{'r_i':>5}")
    for lang in sorted(di_counts, key=lambda k: -di_counts[k]):
        print(f"{lang:<18}{di_counts[lang]:>10}{durations.get(lang, 0):>16.6g}"
              f"{factors.get(lang, 1):>5}")

    # ---- pass 2: write each line r_i times, shuffled ----------------------- #
    out_lines = []
    for raw, lang in raw_lines:
        out_lines.extend([raw] * factors.get(lang, 1))
    random.Random(args.seed).shuffle(out_lines)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines))
        if out_lines:
            f.write("\n")

    print(f"\nlines out        : {len(out_lines)}  "
          f"({len(out_lines) / len(raw_lines):.3f}x), shuffled, seed={args.seed}")
    print(f"written to       : {args.out}")
    print("\nNext: set `train_manifest:` in a (new) config to this file and launch "
          "train_voxcpm_finetune.py as usual. No existing script is modified.")


if __name__ == "__main__":
    main()
