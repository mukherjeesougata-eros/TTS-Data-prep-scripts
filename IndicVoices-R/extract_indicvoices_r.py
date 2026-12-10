#!/usr/bin/env python3
"""
Extract all subsets (language configs) and all splits of
ai4bharat/indicvoices_r (https://huggingface.co/datasets/ai4bharat/indicvoices_r)
into .wav files plus metadata CSV files that mirror the columns shown in the
HF dataset viewer / Data Studio.

The dataset is gated on the Hub, so you must:
  1. Accept the dataset terms on https://huggingface.co/datasets/ai4bharat/indicvoices_r
  2. Authenticate locally, e.g. `huggingface-cli login`, or pass --hf-token,
     or set the HF_TOKEN environment variable.

Output layout:
  <out-dir>/<subset>/<split>/wavs/<file_id>.wav
  <out-dir>/<subset>/<split>/metadata.csv        (file_name + every non-audio column,
                                                    AudioFolder-compatible)
  <out-dir>/metadata_all_<subset>.csv            (subset + split + file_name + every
                                                    non-audio column, one row per sample
                                                    of that subset; rewritten in full on
                                                    every run, so re-running is safe)

Rows are streamed by default, so the full dataset is never materialised on local
disk; set HF_HOME to control where the (tiny) hub cache lives.

Usage:
  python extract_indicvoices_r.py --out-dir /my/data
  python extract_indicvoices_r.py --out-dir /my/data --subsets Hindi Bengali --splits train
"""

import argparse
import csv
import io
import json
import logging
import os
import sys
from pathlib import Path

from datasets import Audio, get_dataset_config_names, get_dataset_split_names, load_dataset
import soundfile as sf
from tqdm import tqdm

DATASET_ID = "ai4bharat/indicvoices_r"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("extract_indicvoices_r")
for noisy in ("httpx", "urllib3", "fsspec", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)



def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True, help="Directory to write wavs/ and metadata into")
    p.add_argument("--hf-token", default=None, help="HF access token (defaults to HF_TOKEN env var or cached login)")
    p.add_argument("--subsets", nargs="+", default=None, help="Language configs to extract (default: all)")
    p.add_argument("--splits", nargs="+", default=None, help="Splits to extract per subset (default: all available)")
    p.add_argument("--no-streaming", action="store_true",
                   help="Materialise the whole split in the HF builder cache before extracting, instead of "
                        "streaming rows. Needs cache space for the full dataset (~1 TB) and cannot be used "
                        "with a cache dir on a gcsfuse/bucket mount.")
    p.add_argument("--num-proc", type=int, default=4, help="Parallel workers for the --no-streaming download")
    p.add_argument("--max-samples", type=int, default=None, help="Cap samples per split (debugging)")
    p.add_argument("--overwrite", action="store_true", help="Re-extract wavs that already exist on disk")
    return p.parse_args()


def resolve_token(cli_token):
    return cli_token or os.environ.get("HF_TOKEN") or True


def value_to_cell(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def pick_file_id(audio, fallback_index):
    path = audio.get("path")
    return Path(path).stem if path else f"{fallback_index:08d}"


def write_wav(wav_path, audio):
    data = audio["bytes"]
    # Source audio in this dataset is already RIFF/WAV PCM_16, so copy the bytes
    # verbatim; only transcode if some subset ships a different container.
    if data[:4] == b"RIFF":
        wav_path.write_bytes(data)
    else:
        samples, sampling_rate = sf.read(io.BytesIO(data), dtype="int16")
        sf.write(wav_path, samples, sampling_rate)


def extract_split(dataset_id, subset, split, out_dir, token, streaming, num_proc, max_samples, overwrite, master_writer):
    split_dir = out_dir / subset / split
    wav_dir = split_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    load_kwargs = dict(path=dataset_id, name=subset, split=split, token=token, streaming=streaming)
    if not streaming:
        load_kwargs["num_proc"] = num_proc
    ds = load_dataset(**load_kwargs)
    # decode=False keeps the raw encoded bytes, avoiding a torchcodec decode
    # round-trip (datasets>=4 hands back an AudioDecoder object otherwise).
    ds = ds.cast_column("audio", Audio(decode=False))

    non_audio_columns = [c for c in ds.column_names if c != "audio"]
    metadata_path = split_dir / "metadata.csv"
    fieldnames = ["file_name"] + non_audio_columns

    total = None
    if not streaming:
        total = len(ds) if max_samples is None else min(len(ds), max_samples)

    n_written, n_skipped, n_failed = 0, 0, 0
    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, example in enumerate(tqdm(ds, total=total, desc=f"{subset}/{split}", unit="sample")):
            if max_samples is not None and i >= max_samples:
                break

            file_id = pick_file_id(example["audio"], i)
            wav_path = wav_dir / f"{file_id}.wav"
            rel_wav_path = f"wavs/{wav_path.name}"

            try:
                if overwrite or not wav_path.exists():
                    write_wav(wav_path, example["audio"])
                else:
                    n_skipped += 1
            except Exception as exc:
                n_failed += 1
                log.warning("Failed to write audio for %s/%s #%d (%s): %s", subset, split, i, file_id, exc)
                continue

            row = {"file_name": rel_wav_path}
            row.update({col: value_to_cell(example[col]) for col in non_audio_columns})
            writer.writerow(row)

            master_row = {"subset": subset, "split": split, "file_name": f"{subset}/{split}/{rel_wav_path}"}
            master_row.update({col: value_to_cell(example[col]) for col in non_audio_columns})
            master_writer.writerow(master_row)

            n_written += 1

    log.info("%s/%s: %d written, %d already existed, %d failed", subset, split, n_written, n_skipped, n_failed)
    return non_audio_columns


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    token = resolve_token(args.hf_token)

    try:
        all_subsets = get_dataset_config_names(DATASET_ID, token=token)
    except Exception as exc:
        log.error(
            "Could not list subsets for %s (%s). Make sure you accepted the dataset "
            "terms on the Hub and are authenticated (huggingface-cli login / --hf-token / HF_TOKEN).",
            DATASET_ID, exc,
        )
        sys.exit(1)

    subsets = args.subsets or all_subsets
    unknown = set(subsets) - set(all_subsets)
    if unknown:
        log.error("Unknown subset(s) requested: %s. Available: %s", sorted(unknown), sorted(all_subsets))
        sys.exit(1)

    splits_by_subset = {}
    for subset in subsets:
        try:
            splits = get_dataset_split_names(DATASET_ID, subset, token=token)
        except Exception as exc:
            log.error("Could not list splits for subset '%s' (%s): %s", subset, DATASET_ID, exc)
            sys.exit(1)
        splits_by_subset[subset] = args.splits or splits

    log.info("Subsets to extract (%d): %s", len(subsets), subsets)
    log.info("Total subset/split pairs to extract: %d", sum(len(s) for s in splits_by_subset.values()))

    # All configs of this dataset share the same schema, so a single header
    # (taken from the first split) covers every subsequent row.
    probe_ds = load_dataset(DATASET_ID, name=subsets[0], split=splits_by_subset[subsets[0]][0], token=token, streaming=True)
    non_audio_columns = [c for c in probe_ds.column_names if c != "audio"]
    fieldnames = ["subset", "split", "file_name"] + non_audio_columns

    for subset in subsets:
        master_path = out_dir / f"metadata_all_{subset}.csv"
        with open(master_path, "w", newline="", encoding="utf-8") as mf:
            master_writer = csv.DictWriter(mf, fieldnames=fieldnames, restval="", extrasaction="ignore")
            master_writer.writeheader()

            for split in splits_by_subset[subset]:
                extract_split(
                    dataset_id=DATASET_ID,
                    subset=subset,
                    split=split,
                    out_dir=out_dir,
                    token=token,
                    streaming=not args.no_streaming,
                    num_proc=args.num_proc,
                    max_samples=args.max_samples,
                    overwrite=args.overwrite,
                    master_writer=master_writer,
                )
        log.info("%s: combined metadata -> %s", subset, master_path)

    log.info("Done.")


if __name__ == "__main__":
    main()
    # All output files are closed by now; skip interpreter shutdown, which hangs
    # in an fsspec/hf_xet atexit handler after streaming.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
