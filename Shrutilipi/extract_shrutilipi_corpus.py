#!/usr/bin/env python3
"""
Extract every split of every subset (language config) of ai4bharat/Shrutilipi
into .wav files plus a metadata file whose columns match the Hugging Face
Dataset Viewer / Data Studio table for this dataset:

    audio_filepath | text | duration | lang

The `audio_filepath` column is the audio player in the viewer; here it is kept
as-is (the original path recorded inside the parquet files, purely for lineage)
and a `file_name` column is appended -- a path, relative to the metadata file,
to the extracted .wav clip. That makes each output folder a valid Hugging Face
`AudioFolder` dataset as well -- with one caveat: `AudioFolder` rejects a folder
holding both a metadata.csv and a metadata.jsonl, so pass `--metadata-format csv`
(or `jsonl`) if you want to load the output back with
`load_dataset("audiofolder", data_dir=...)`.

Output layout (one folder per subset, one per split inside it):

    <out_dir>/
      assamese/
        train/
          audio/*.wav
          metadata.csv
          metadata.jsonl
      bengali/
        train/
          audio/*.wav
          metadata.csv
          metadata.jsonl
      ... (16 language subsets)

Usage:
    pip install "datasets>=2.19" soundfile tqdm huggingface_hub
    pip install librosa      # optional, only for codecs libsndfile cannot decode

    huggingface-cli login   # ai4bharat/Shrutilipi is gated -- required once

    python extract_shrutilipi_corpus.py                          # everything
    python extract_shrutilipi_corpus.py --configs hindi,tamil    # some subsets
    python extract_shrutilipi_corpus.py --limit 50               # smoke test
    python extract_shrutilipi_corpus.py --no-streaming           # faster, more disk
    python extract_shrutilipi_corpus.py --out-dir /my/data --hf-cache-dir /my/cache
    python extract_shrutilipi_corpus.py --metadata-format csv       # AudioFolder-loadable
    python extract_shrutilipi_corpus.py --list                      # subsets/splits only

Notes:
    - The subsets and their splits are discovered from the Hub at runtime, so
      "all splits of all subsets" stays correct even if AI4Bharat adds more.
      ALL_CONFIGS below is only a fallback/for reference (16 languages, `train`
      split only at the time of writing).
    - Shrutilipi is ~271 GB of audio (6400+ hours) as stored on the Hub, and
      decoded .wav output is larger still. Everything defaults to /workspace
      (1 PB free) rather than /devwork (~180 GB free). Use --limit while testing.
    - ai4bharat/Shrutilipi is gated on the Hub, and the gate is *manually*
      approved: being logged in is not enough, your account has to be on the
      authorized list or every file request comes back 403 ("you are not in the
      authorized list"). Request access on the dataset page, then
      `huggingface-cli login` (or pass --token).
    - Do not point HF_HOME at a scratch directory to relocate the cache: the
      login token lives at $HF_HOME/token, so that hides your credentials and
      turns every request into a 401. Use --hf-cache-dir, which moves only the
      hub/datasets caches.
    - Re-running the script skips .wav files that already exist, so it is safe
      to interrupt and resume.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
import json
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_ID = "ai4bharat/Shrutilipi"

# Fallback list, used only if the Hub cannot be queried for the config list.
ALL_CONFIGS = [
    "assamese",
    "bengali",
    "dogri",
    "gujarati",
    "hindi",
    "kannada",
    "konkani",
    "maithili",
    "malayalam",
    "marathi",
    "nepali",
    "odia",
    "punjabi",
    "sanskrit",
    "tamil",
    "telugu",
]
FALLBACK_SPLITS = ["train"]

# Written under /workspace (1 PB free) instead of next to the script on
# /devwork, which has nowhere near enough room for this corpus.
WORKSPACE_DIR = Path("/workspace/Sougata/Dataset/TTS_data/Shrutilipi")
DEFAULT_OUT_DIR = WORKSPACE_DIR / "extracted"
DEFAULT_HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"

AUDIO_COLUMN = "audio_filepath"

# Column order exactly as shown in the Hub dataset viewer, plus `file_name`
# (relative path to the extracted .wav).
METADATA_COLUMNS = [
    "audio_filepath",
    "text",
    "duration",
    "lang",
    "file_name",
]


def sanitize(value) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def build_filename(example: dict, index: int, seen: set[str]) -> str:
    """Name the clip after its original audio path, keeping names unique."""
    raw = example.get(AUDIO_COLUMN)
    source = raw.get("path") if isinstance(raw, dict) else None
    stem = Path(str(source)).stem if source else ""
    stem = sanitize(stem) if stem else f"{index:08d}"

    name = f"{stem}.wav"
    if name in seen:
        # Basenames repeat across the corpus -- disambiguate with the row index.
        name = f"{stem}_{index:08d}.wav"
    seen.add(name)
    return name


def write_wav(raw: dict, filepath: Path) -> None:
    """Write the audio bytes as a .wav file, decoding first if needed."""
    data = raw.get("bytes")
    if data and data[:4] == b"RIFF":
        # Already a WAV container -- write the bytes as-is.
        filepath.write_bytes(data)
        return

    import soundfile as sf

    source = io.BytesIO(data) if data else raw["path"]
    try:
        samples, sample_rate = sf.read(source)
    except Exception:
        # libsndfile cannot handle every codec (e.g. mp3 on older builds);
        # librosa/audioread can, at the cost of a resample-free float decode.
        import librosa

        if isinstance(source, io.BytesIO):
            source.seek(0)
        samples, sample_rate = librosa.load(source, sr=None, mono=False)
        if samples.ndim > 1:
            samples = samples.T
    sf.write(filepath, samples, sample_rate)


def discover_configs(token: str | None) -> list[str]:
    from datasets import get_dataset_config_names

    try:
        configs = get_dataset_config_names(DATASET_ID, token=token)
    except Exception as exc:
        print(f"Could not list configs from the Hub ({exc}); using the built-in list.")
        return list(ALL_CONFIGS)
    return [c for c in configs if c != "default"] or list(ALL_CONFIGS)


def discover_splits(config: str, token: str | None) -> list[str]:
    from datasets import get_dataset_split_names

    try:
        return list(get_dataset_split_names(DATASET_ID, config, token=token))
    except Exception as exc:
        print(f"[{config}] could not list splits ({exc}); assuming {FALLBACK_SPLITS}.")
        return list(FALLBACK_SPLITS)


def extract_split(
    config: str,
    split: str,
    out_dir: Path,
    streaming: bool,
    limit: int | None,
    token: str | None,
    overwrite: bool,
    metadata_format: str = "both",
) -> None:
    # Imported here (not at module load) so HF_HOME/HF_DATASETS_CACHE/HF_HUB_CACHE
    # are guaranteed to be set to the user's chosen --hf-cache-dir before these
    # libraries read them.
    from datasets import Audio, load_dataset
    from huggingface_hub.utils import HfHubHTTPError
    from tqdm import tqdm

    split_dir = out_dir / config / split
    audio_dir = split_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{config}/{split}] loading {DATASET_ID} (streaming={streaming}) ...")
    try:
        ds = load_dataset(DATASET_ID, config, split=split, streaming=streaming, token=token)
    except HfHubHTTPError as exc:
        raise SystemExit(
            f"Failed to access {DATASET_ID}. This dataset is gated on the Hub -- run "
            f"`huggingface-cli login` and/or pass --token after accepting its terms. "
            f"Original error: {exc}"
        )

    # Keep the raw encoded bytes instead of decoding to a numpy array -- cheaper,
    # and most source clips are already WAV-encoded.
    ds = ds.cast_column(AUDIO_COLUMN, Audio(decode=False))

    total = None
    if limit is not None:
        ds = itertools.islice(ds, limit)
        total = limit
    elif not streaming:
        total = len(ds)

    csv_path = split_dir / "metadata.csv"
    jsonl_path = split_dir / "metadata.jsonl"
    want_csv = metadata_format in ("csv", "both")
    want_jsonl = metadata_format in ("jsonl", "both")

    with contextlib.ExitStack() as stack:
        csv_f = (
            stack.enter_context(open(csv_path, "w", newline="", encoding="utf-8"))
            if want_csv
            else None
        )
        jsonl_f = (
            stack.enter_context(open(jsonl_path, "w", encoding="utf-8")) if want_jsonl else None
        )
        writer = None
        if csv_f is not None:
            writer = csv.DictWriter(csv_f, fieldnames=METADATA_COLUMNS)
            writer.writeheader()

        seen: set[str] = set()
        n_written = n_skipped_existing = 0
        for i, example in enumerate(tqdm(ds, total=total, desc=f"{config}/{split}", unit="clip")):
            file_name = build_filename(example, i, seen)
            wav_path = audio_dir / file_name

            if overwrite or not wav_path.exists():
                write_wav(example[AUDIO_COLUMN], wav_path)
            else:
                n_skipped_existing += 1

            raw_audio = example.get(AUDIO_COLUMN)
            row = {
                "audio_filepath": raw_audio.get("path") if isinstance(raw_audio, dict) else raw_audio,
                "text": example.get("text"),
                "duration": example.get("duration"),
                "lang": example.get("lang"),
                "file_name": f"audio/{file_name}",
            }
            if writer is not None:
                writer.writerow(row)
            if jsonl_f is not None:
                jsonl_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_written += 1

    written_files = " and ".join(
        [p.name for p, want in ((csv_path, want_csv), (jsonl_path, want_jsonl)) if want]
    )
    print(
        f"[{config}/{split}] done: {n_written} rows written to {written_files} "
        f"({n_skipped_existing} .wav files already existed and were kept as-is)"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default=None,
        help="Comma-separated list of subsets/languages to extract "
        "(default: every subset the Hub reports for this dataset)",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated list of splits to extract "
        "(default: every split each subset has)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only extract the first N examples per split (useful for a smoke test)",
    )
    parser.add_argument(
        "--no-streaming",
        dest="streaming",
        action="store_false",
        help="Download the full split locally first instead of streaming row-by-row "
        "(faster per-row, needs much more disk space for the cache)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face Hub token (defaults to the token from `huggingface-cli login`)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract .wav files even if they already exist",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=DEFAULT_HF_CACHE_DIR,
        help=f"Directory for the Hugging Face hub/datasets cache (default: {DEFAULT_HF_CACHE_DIR})",
    )
    parser.add_argument(
        "--metadata-format",
        choices=["both", "csv", "jsonl"],
        default="both",
        help="Which metadata file(s) to write (default: both). Hugging Face `AudioFolder` "
        "refuses a folder containing both, so pass csv or jsonl to load the output back "
        "with load_dataset(\"audiofolder\", ...)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the subsets and splits that would be extracted, then exit",
    )
    parser.set_defaults(streaming=True)
    return parser.parse_args()


def main():
    args = parse_args()

    args.hf_cache_dir.mkdir(parents=True, exist_ok=True)
    # Deliberately *not* setting HF_HOME: huggingface_hub stores the token from
    # `huggingface-cli login` at $HF_HOME/token, so repointing HF_HOME hides the
    # login and every request to this gated dataset comes back 401. Setting just
    # these two redirects all the bulk data without touching credentials.
    os.environ["HF_DATASETS_CACHE"] = str(args.hf_cache_dir / "datasets")
    os.environ["HF_HUB_CACHE"] = str(args.hf_cache_dir / "hub")
    print(f"Using HF cache dir: {args.hf_cache_dir}")

    available = discover_configs(args.token)
    if args.configs:
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = set(configs) - set(available)
        if unknown:
            raise SystemExit(
                f"Unknown subset(s) {sorted(unknown)}; available subsets are {available}"
            )
    else:
        configs = available
    print(f"Subsets to extract ({len(configs)}): {', '.join(configs)}")

    wanted_splits = None
    if args.splits:
        wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    plan: list[tuple[str, list[str]]] = []
    for config in configs:
        splits = discover_splits(config, args.token)
        if wanted_splits is not None:
            missing = set(wanted_splits) - set(splits)
            if missing:
                print(f"[{config}] skipping absent split(s) {sorted(missing)} (has {splits})")
            splits = [s for s in wanted_splits if s in splits]
        plan.append((config, splits))

    if args.list:
        for config, splits in plan:
            print(f"  {config}: {', '.join(splits) if splits else '(nothing to do)'}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for config, splits in plan:
        for split in splits:
            extract_split(
                config=config,
                split=split,
                out_dir=args.out_dir,
                streaming=args.streaming,
                limit=args.limit,
                token=args.token,
                overwrite=args.overwrite,
                metadata_format=args.metadata_format,
            )


if __name__ == "__main__":
    main()
