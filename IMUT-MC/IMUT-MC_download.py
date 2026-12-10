#!/usr/bin/env python3
"""
Download all files from a Science Data Bank (scidb.cn) dataset.

Dataset: Mongolian speech corpus IMUT-MC
URL:     https://www.scidb.cn/en/detail?dataSetId=0504dcf639c24fa5b46db9492508c24b

How it works:
  1. scidb.cn exposes an undocumented endpoint that returns direct download
     URLs for every file in a dataset:
        /api/sdb-filetree-service/getAllUrl?dataSetId=<id>&type=journal&version=V1&global=en
  2. Those URLs point at download.scidb.cn but the `path` query param arrives
     with raw (unescaped) unicode, which the download server rejects with 400.
     We re-encode each URL before requesting it.

Downloads are resumable: re-run the script and it continues partial files
(via an HTTP Range request) and skips files that are already complete.

Usage:
  python3 IMUT-MC_download.py [OUTPUT_DIR]

  OUTPUT_DIR   Directory to download into. Defaults to DEFAULT_OUT_DIR below.
               Can also be set via the SCIDB_OUT_DIR environment variable.
"""

import argparse
import os
import sys
import urllib.parse
import urllib.request

DATASET_ID = "0504dcf639c24fa5b46db9492508c24b"
VERSION = "V1"

# Default download location (used when no directory is given on the command
# line or via the SCIDB_OUT_DIR environment variable). Edit this to change the
# built-in default.
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

LIST_URL = (
    "https://www.scidb.cn/api/sdb-filetree-service/getAllUrl"
    f"?dataSetId={DATASET_ID}&type=journal&version={VERSION}&global=en"
)
HEADERS = {"User-Agent": "Mozilla/5.0"}


def get_file_urls():
    """Return list of (filename, properly-encoded url)."""
    req = urllib.request.Request(LIST_URL, headers=HEADERS)
    raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        u = urllib.parse.urlsplit(line)
        qs = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        url = urllib.parse.urlunsplit(
            (u.scheme, u.netloc, u.path, urllib.parse.urlencode(qs), "")
        )
        name = qs.get("fileName") or os.path.basename(qs.get("path", "file"))
        out.append((name, url))
    return out


def download(name, url, dest_dir):
    dest = os.path.join(dest_dir, name)
    part = dest + ".part"

    # Discover remote size.
    head = urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60)
    total = int(head.headers.get("Content-Length", 0))
    head.close()

    if os.path.exists(dest) and total and os.path.getsize(dest) == total:
        print(f"  [skip] {name} already complete ({total/1e6:.1f} MB)")
        return

    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have and total and have >= total:
        os.replace(part, dest)
        print(f"  [done] {name}")
        return

    req = urllib.request.Request(url, headers=dict(HEADERS))
    mode = "wb"
    if have:
        req.add_header("Range", f"bytes={have}-")
        mode = "ab"
        print(f"  [resume] {name} from {have/1e6:.1f} MB")
    else:
        print(f"  [get] {name} ({total/1e6:.1f} MB)")

    resp = urllib.request.urlopen(req, timeout=120)
    downloaded = have
    with open(part, mode) as f:
        while True:
            chunk = resp.read(1 << 20)  # 1 MiB
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = 100 * downloaded / total
                sys.stdout.write(f"\r      {downloaded/1e6:8.1f}/{total/1e6:.1f} MB ({pct:5.1f}%)")
                sys.stdout.flush()
    if total:
        sys.stdout.write("\n")
    os.replace(part, dest)


def main():
    parser = argparse.ArgumentParser(
        description="Download all files from the SciDB IMUT-MC dataset."
    )
    parser.add_argument(
        "out_dir",
        nargs="?",
        default=os.environ.get("SCIDB_OUT_DIR", DEFAULT_OUT_DIR),
        help="Directory to download into "
        "(default: $SCIDB_OUT_DIR or %(default)s).",
    )
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    os.makedirs(out_dir, exist_ok=True)
    files = get_file_urls()
    print(f"Found {len(files)} files. Saving to {out_dir}\n")
    for name, url in files:
        try:
            download(name, url, out_dir)
        except Exception as e:
            print(f"\n  [ERROR] {name}: {e}  (re-run to resume)")
    print("\nDone.")


if __name__ == "__main__":
    main()
