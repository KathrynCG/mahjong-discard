#!/bin/sh
# Download Mortal v4 weights via hf-mirror into ./mortal.pth
set -e
OUT="${1:-./mortal.pth}"
curl -L --max-time 1800 -o "$OUT" \
  https://hf-mirror.com/Yuchen1457/mortal-582500/resolve/main/mortal_582500.pth
ls -lh "$OUT"
