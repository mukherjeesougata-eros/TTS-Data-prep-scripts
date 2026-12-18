#!/usr/bin/env python3
"""
Language-level repetition factors for massively multilingual TTS data.

Implements Eq. 2 of the data-resampling strategy:

    r_i = max(1, round( (D_max / D_i) ** (1 - beta) ))

where
    D_i    = total audio duration of language i,
    D_max  = maximum per-language duration (default: the largest D_i),
    beta   in [0, 1] controls smoothing:
               beta = 1.0  -> natural long tail  (every r_i == 1)
               beta = 0.0  -> uniform across languages
               beta = 0.8  -> paper default.

This is a SELF-CONTAINED utility. It imports nothing from the VoxCPM package
and edits no existing file. The person running it supplies D_i (and, if they
wish, D_max and beta) and gets back the repetition factor per language. It can
optionally upsample a JSONL manifest by repeating each language's samples r_i
times.

------------------------------------------------------------------------------
Providing D_i  (pick ONE source)
------------------------------------------------------------------------------
  --durations FILE        JSON  {"Hindi": 1234.5, "Sindhi": 100.0, ...}
                          or CSV with a header, two columns: language,duration
  --duration lang=value   inline, repeatable:
                          --duration Hindi=1234.5 --duration Sindhi=100

The duration unit is irrelevant (seconds, hours, minutes) because the formula
uses only the ratio D_max / D_i -- just be consistent.

------------------------------------------------------------------------------
Overriding D_max and beta
------------------------------------------------------------------------------
  --beta 0.8              smoothing (default 0.8)
  --dmax 99999            force D_max; omit to use max(D_i)
  --max-repetition 0      optional hard cap on any r_i (0 = uncapped)

------------------------------------------------------------------------------
Examples
------------------------------------------------------------------------------
  # factors only, from a JSON of durations, paper default beta
  python compute_repetition_factors.py --durations durations.json

  # custom beta and an explicit D_max, write the table to JSON
  python compute_repetition_factors.py --durations durations.csv \
         --beta 0.5 --dmax 500000 --out factors.json

  # inline durations, no file
  python compute_repetition_factors.py \
         --duration Hindi=1e6 --duration Sindhi=2e4 --beta 0.8

  # also upsample a manifest that carries a language_id field
  python compute_repetition_factors.py --durations durations.json \
         --manifest train.jsonl --lang-key language_id \
         --out-manifest train_resampled.jsonl --seed 1234
"""

import argparse
import csv
import json
import math
import os
import random
import sys


# --------------------------------------------------------------------------- #
# Core: Eq. 2
# --------------------------------------------------------------------------- #
def repetition_factor(d_i, d_max, beta, max_repetition=0):
    """One language's r_i = max(1, round((D_max / D_i) ** (1 - beta)))."""
    if d_i <= 0:
        return 1
    ratio = (d_max / d_i) ** (1.0 - beta)
    # floor(x + 0.5) implements round-half-UP, matching the paper's round().
    # Python's built-in round() is round-half-to-EVEN (banker's rounding), so
    # round(2.5) == 2 -- that would bias low-resource factors downward, the
    # opposite of what the method intends. See the project discussion.
    r = int(math.floor(ratio + 0.5))
    r = max(1, r)
    if max_repetition > 0:
        r = min(r, max_repetition)
    return r


def compute_factors(durations, beta, dmax=None, max_repetition=0):
    """durations: {lang: D_i}. Returns (factors, d_max_used)."""
    if not durations:
        raise ValueError("no durations provided")
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    d_max = float(dmax) if dmax is not None else max(durations.values())
    if d_max <= 0:
        raise ValueError(f"D_max must be > 0, got {d_max}")
    factors = {
        lang: repetition_factor(float(d_i), d_max, beta, max_repetition)
        for lang, d_i in durations.items()
    }
    return factors, d_max


# --------------------------------------------------------------------------- #
# Reading D_i
# --------------------------------------------------------------------------- #
def load_durations_file(path):
    """JSON object {lang: D_i} or a 2-column CSV (language,duration) w/ header."""
    if not os.path.isfile(path):
        sys.exit(f"ERROR: durations file not found: {path}")
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            sys.exit("ERROR: JSON durations must be an object {language: duration}")
        return {str(k): float(v) for k, v in obj.items()}
    # otherwise treat as CSV
    durations = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        sys.exit("ERROR: empty CSV")
    start = 1 if rows[0] and not _is_number(rows[0][-1]) else 0  # skip header row
    for ln, row in enumerate(rows[start:], start + 1):
        if len(row) < 2 or not row[0].strip():
            continue
        try:
            durations[row[0].strip()] = float(row[1])
        except ValueError:
            sys.exit(f"ERROR: {path}:{ln}: duration '{row[1]}' is not a number")
    return durations


def parse_inline(pairs):
    """['Hindi=1234.5', 'Sindhi=100'] -> {lang: D_i}."""
    durations = {}
    for p in pairs:
        if "=" not in p:
            sys.exit(f"ERROR: --duration expects lang=value, got {p!r}")
        lang, val = p.split("=", 1)
        try:
            durations[lang.strip()] = float(val)
        except ValueError:
            sys.exit(f"ERROR: --duration {p!r}: '{val}' is not a number")
    return durations


def _is_number(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# Optional: apply factors to a manifest
# --------------------------------------------------------------------------- #
def upsample_manifest(in_path, out_path, factors, lang_key, seed):
    """Repeat each line r_i times (by its language), shuffle, write out."""
    if not os.path.isfile(in_path):
        sys.exit(f"ERROR: manifest not found: {in_path}")
    lines = []
    n_in = 0
    missing = {}
    with open(in_path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            n_in += 1
            obj = json.loads(raw)
            lang = obj.get(lang_key)
            r = factors.get(lang, 1)
            if lang not in factors:
                missing[lang] = missing.get(lang, 0) + 1
            lines.extend([raw] * r)
    random.Random(seed).shuffle(lines)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        if lines:
            f.write("\n")
    return n_in, len(lines), missing


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_argument_group("source of D_i (use --durations and/or --duration)")
    src.add_argument("--durations", help="JSON {lang: D_i} or CSV language,duration")
    src.add_argument("--duration", action="append", default=[], metavar="LANG=VALUE",
                     help="inline per-language duration; repeatable")

    ap.add_argument("--beta", type=float, default=0.8,
                    help="smoothing beta in [0,1] (default 0.8)")
    ap.add_argument("--dmax", type=float, default=None,
                    help="override D_max (default: max of the given D_i)")
    ap.add_argument("--max-repetition", type=int, default=0,
                    help="hard cap on any r_i (0 = uncapped)")
    ap.add_argument("--out", help="write the factor table to JSON")

    man = ap.add_argument_group("optional: apply the factors to a manifest")
    man.add_argument("--manifest", help="input JSONL to upsample")
    man.add_argument("--out-manifest", help="output JSONL")
    man.add_argument("--lang-key", default="language_id",
                     help="field holding the language (default: language_id)")
    man.add_argument("--seed", type=int, default=1234,
                     help="shuffle seed for the upsampled manifest")
    args = ap.parse_args()

    # ---- gather D_i -------------------------------------------------------- #
    durations = {}
    if args.durations:
        durations.update(load_durations_file(args.durations))
    if args.duration:
        durations.update(parse_inline(args.duration))  # inline overrides file
    if not durations:
        ap.error("no durations given; use --durations FILE or --duration lang=value")

    # ---- compute Eq. 2 ----------------------------------------------------- #
    factors, d_max = compute_factors(
        durations, beta=args.beta, dmax=args.dmax,
        max_repetition=args.max_repetition,
    )

    # ---- report ------------------------------------------------------------ #
    print(f"beta            : {args.beta}")
    print(f"D_max           : {d_max:.4g}"
          + ("  (given)" if args.dmax is not None else "  (= max D_i)"))
    print(f"max_repetition  : {args.max_repetition or 'uncapped'}")
    print(f"languages       : {len(factors)}")
    print(f"{'language':<20}{'D_i':>16}{'D_max/D_i':>12}{'r_i':>6}")
    total_before = total_after = 0
    for lang in sorted(factors, key=lambda k: -durations[k]):
        d_i = durations[lang]
        ratio = d_max / d_i if d_i > 0 else float("inf")
        print(f"{lang:<20}{d_i:>16.4g}{ratio:>12.2f}{factors[lang]:>6}")
        total_before += d_i
        total_after += d_i * factors[lang]
    print(f"\neffective-duration multiplier (sum r_i*D_i / sum D_i): "
          f"{total_after / total_before:.3f}x")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"beta": args.beta, "d_max": d_max,
                       "max_repetition": args.max_repetition,
                       "factors": factors}, f, indent=2, ensure_ascii=False)
        print(f"factor table written to: {args.out}")

    # ---- optional manifest upsampling -------------------------------------- #
    if args.manifest or args.out_manifest:
        if not (args.manifest and args.out_manifest):
            ap.error("--manifest and --out-manifest must be given together")
        n_in, n_out, missing = upsample_manifest(
            args.manifest, args.out_manifest, factors, args.lang_key, args.seed
        )
        print(f"\nmanifest: {n_in} -> {n_out} lines "
              f"({n_out / max(1, n_in):.2f}x), shuffled, seed={args.seed}")
        if missing:
            tot = sum(missing.values())
            print(f"WARNING: {tot} line(s) had a language not in the factor table "
                  f"(kept once each): {dict(list(missing.items())[:8])}"
                  + (" ..." if len(missing) > 8 else ""))
        print(f"written to: {args.out_manifest}")


if __name__ == "__main__":
    main()
