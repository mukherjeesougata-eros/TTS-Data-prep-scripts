#!/usr/bin/env python3
"""
Download the ENTIRE Common Voice organization from Mozilla Data Collective.

Reality checks baked in:
  * MDC caps each org at 30 dataset downloads/day -> this script stops cleanly
    when it hits the cap. Just re-run it daily (or cron it) until done.
  * Progress is tracked in downloaded.txt, so re-runs skip finished datasets.
  * The SDK resumes partially-downloaded files automatically.

Prereqs:
  pip install -U datacollective
  export MDC_API_KEY="...."                 # from Account -> Credentials on MDC
  export MDC_DOWNLOAD_PATH="/devwork/Sougata/Dataset/TTS_data/CommonVoice"
  bash get_ids.sh                            # populates dataset_ids.txt
"""
import os
import time

from datacollective import download_dataset

BASE = "/devwork/Sougata/Dataset/TTS_data/CommonVoice"
IDS_FILE = os.path.join(BASE, "dataset_ids.txt")
DONE_FILE = os.path.join(BASE, "downloaded.txt")
FAIL_FILE = os.path.join(BASE, "failed.txt")

# Stop after this many *successful* downloads in one run (org cap is 30/day).
DAILY_LIMIT = 30


def load_set(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {line.strip() for line in f if line.strip()}


def append(path, value):
    with open(path, "a") as f:
        f.write(value + "\n")


def main():
    if not os.environ.get("MDC_API_KEY"):
        raise SystemExit("Set MDC_API_KEY first (export MDC_API_KEY=...).")
    if not os.path.exists(IDS_FILE):
        raise SystemExit(f"{IDS_FILE} missing. Run: bash get_ids.sh")

    ids = [l.strip() for l in open(IDS_FILE) if l.strip() and not l.startswith("#")]
    done = load_set(DONE_FILE)
    remaining = [i for i in ids if i not in done]

    print(f"Total: {len(ids)} | done: {len(done)} | remaining: {len(remaining)}")

    got = 0
    for ds_id in remaining:
        if got >= DAILY_LIMIT:
            print(f"Reached self-imposed daily limit ({DAILY_LIMIT}). Re-run tomorrow.")
            break
        try:
            print(f"[{got + 1}/{DAILY_LIMIT}] downloading {ds_id} ...")
            download_dataset(ds_id)            # honors MDC_DOWNLOAD_PATH, auto-resumes
            append(DONE_FILE, ds_id)
            got += 1
        except Exception as e:                 # noqa: BLE001
            msg = str(e).lower()
            if any(k in msg for k in ("429", "rate", "limit", "quota")):
                print("Hit MDC daily download cap. Progress saved; re-run tomorrow.")
                break
            print(f"  FAILED {ds_id}: {e}")
            append(FAIL_FILE, ds_id)
        time.sleep(2)                          # be polite between requests

    done = load_set(DONE_FILE)
    print(f"\nDone this run: {got} | overall {len(done)}/{len(ids)} complete.")
    if len(done) < len(ids):
        print("Not finished — run again (daily) until 'remaining' hits 0.")


if __name__ == "__main__":
    main()
