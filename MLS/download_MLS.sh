#!/bin/bash
BASE="https://dl.fbaipublicfiles.com/mls"
DEST="/workspace/Sougata/dataset_1/TTS_data/MLS/"    # your target directory
mkdir -p "$DEST"

# ASR sets — opus (compressed). For flac, drop the "_opus"
for lang in english german dutch french spanish italian portuguese polish; do
  wget -c "${BASE}/mls_${lang}_opus.tar.gz" -P "$DEST"
done

# LM resources
for lang in english german dutch french spanish italian portuguese polish; do
  wget -c "${BASE}/mls_lm_${lang}.tar.gz" -P "$DEST"
done

# Other resources
wget -c "${BASE}/lv_text.tar.gz" -P "$DEST"
wget -c "${BASE}/unrated_transcripts.tar.gz" -P "$DEST"
wget -c "${BASE}/md5sum.txt" -P "$DEST"