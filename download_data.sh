#!/usr/bin/env bash
# Download the raw corpora into data/raw/extracted/.
# Only needed to rebuild the dataset with prepare_data.py; the processed audio is already in data/.
set -euo pipefail
cd "$(dirname "$0")"
OUT=data/raw/extracted
mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

curl -fL --retry 3 -o "$TMP/test-clean.tar.gz" https://www.openslr.org/resources/12/test-clean.tar.gz
tar -xzf "$TMP/test-clean.tar.gz" -C "$OUT"

for name in PSTATION PCAFETER; do
  if ! curl -fL --retry 3 -o "$TMP/$name.zip" "https://zenodo.org/records/1227121/files/${name}_16k.zip"; then
    echo "Zenodo refused the download. Get ${name}_16k.zip in a browser from" >&2
    echo "https://zenodo.org/records/1227121 and unzip it into $OUT/" >&2
    exit 1
  fi
  unzip -qo "$TMP/$name.zip" -d "$OUT"
done
echo "Raw data is in $OUT"
