#!/usr/bin/env bash
# Scrape every dataset ID under the Common Voice organization on Mozilla Data Collective.
# Re-run any time to refresh the list (new datasets get appended on next download run).
set -euo pipefail

ORG_URL="https://mozilladatacollective.com/organization/cmfh0j9o10006ns07jq45h7xk"
OUT="/devwork/Sougata/Dataset/TTS_data/CommonVoice/dataset_ids.txt"

curl -sL "$ORG_URL" \
  | grep -oE 'datasets/(cm[a-z0-9]{18,})' \
  | sed 's#datasets/##' \
  | sort -u > "$OUT"

echo "Wrote $(wc -l < "$OUT") unique dataset IDs to $OUT"
