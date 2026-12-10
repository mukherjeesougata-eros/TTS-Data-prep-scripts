import os

# ---------------------------------------------------------------------------
# Point EVERYTHING at a single target directory so nothing lands in
# /home/sougata.mukherjee/.cache. These must be set BEFORE importing
# `datasets` / `huggingface_hub`, because those libraries read the cache
# location at import time.
# ---------------------------------------------------------------------------
TARGET_DIR = "/workspace/Sougata/dataset_1/ASR_data/ReazonSpeech/"

HF_HOME = os.path.join(TARGET_DIR, "hf_home")          # HF caches, tokens, etc.
HF_DATASETS_CACHE = os.path.join(HF_HOME, "datasets")  # processed dataset cache
HF_HUB_CACHE = os.path.join(HF_HOME, "hub")            # downloaded files (hub)

os.environ["HF_HOME"] = HF_HOME
os.environ["HF_DATASETS_CACHE"] = HF_DATASETS_CACHE
os.environ["HF_HUB_CACHE"] = HF_HUB_CACHE
os.environ["HUGGINGFACE_HUB_CACHE"] = HF_HUB_CACHE      # legacy name, kept for safety
os.environ["XDG_CACHE_HOME"] = os.path.join(TARGET_DIR, "xdg_cache")

# Give huggingface_hub's own downloader a generous timeout too (belt & braces).
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")

for _d in (HF_HOME, HF_DATASETS_CACHE, HF_HUB_CACHE, os.environ["XDG_CACHE_HOME"]):
    os.makedirs(_d, exist_ok=True)

import time

import aiohttp
from datasets import DownloadConfig, load_dataset

# Prefer the token from the environment; fall back to the literal so the script
# keeps working. NOTE: rotate this token on huggingface.co and export it via
#   export HF_TOKEN=hf_xxx
# instead of hard-coding it in the file.
HF_TOKEN = os.environ.get("HF_TOKEN")  # set: export HF_TOKEN=hf_xxx

# The default fsspec/aiohttp timeout is too short for these large tar archives,
# which is what produced the `FSTimeoutError`. total=None => no overall cap (the
# files are big), but sock_connect / sock_read still abort a genuinely dead
# connection so a retry can kick in.
STORAGE_OPTIONS = {
    "client_kwargs": {
        "timeout": aiohttp.ClientTimeout(
            total=None,
            connect=60,
            sock_connect=60,
            sock_read=300,
        )
    }
}

download_config = DownloadConfig(
    max_retries=10,          # retry an individual file on transient errors
    resume_download=True,    # resume partially-downloaded files
    token=HF_TOKEN,
    storage_options=STORAGE_OPTIONS,
)

# A single network hiccup shouldn't throw away hours of progress. Every archive
# that finishes is cached, so re-entering load_dataset() skips what's already on
# disk and continues from where it stopped.
MAX_ATTEMPTS = 100

for attempt in range(1, MAX_ATTEMPTS + 1):
    try:
        ds = load_dataset(
            "reazon-research/reazonspeech",
            "all",
            trust_remote_code=True,
            cache_dir=HF_DATASETS_CACHE,
            token=HF_TOKEN,
            download_config=download_config,
        )
        break
    except Exception as e:  # noqa: BLE001 - retry on any transient download error
        print(f"[attempt {attempt}/{MAX_ATTEMPTS}] load_dataset failed: "
              f"{type(e).__name__}: {e}", flush=True)
        if attempt == MAX_ATTEMPTS:
            raise
        backoff = min(120, 10 * attempt)
        print(f"  retrying in {backoff}s (cached archives will be reused)...",
              flush=True)
        time.sleep(backoff)

print("Done. Dataset loaded:", flush=True)
print(ds, flush=True)
