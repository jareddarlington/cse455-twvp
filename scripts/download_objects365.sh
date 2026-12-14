#!/bin/bash
# Download a SUBSET of Objects365 v2 from the official host. Sequential, one connection,
# resumable (curl -C -). Re-running skips finished parts (.done markers).
# Usage: scripts/download_objects365.sh            (defaults below)
#        TRAIN_PATCHES="0 1 2" VAL_PATCHES="16 17 18" scripts/download_objects365.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
BASE='https://dorc.ks3-cn-beijing.ksyun.com/data-set/2020Objects365%E6%95%B0%E6%8D%AE%E9%9B%86'
TRAIN_PATCHES=${TRAIN_PATCHES:-"0 1"}   # ~69k imgs; enough for ~18k candidates
VAL_PATCHES=${VAL_PATCHES:-"16 17 18"}   # v2 val patches (16-43)
RAW=$O365_DIR/raw; IMG=$O365_DIR/images; ANN=$O365_DIR/annotations
mkdir -p "$RAW" "$IMG/train" "$IMG/val" "$ANN"

fetch() {  # url dest
  local url=$1 dest=$2
  [ -f "$dest.done" ] && { echo "skip $(basename "$dest")"; return; }
  echo "$(date +%T) get $(basename "$dest")"
  local i
  for i in 1 2 3 4 5 6 7 8; do   # old curl on compute nodes: no --retry-all-errors, so loop
    curl -fL --retry 5 --retry-delay 20 -C - -o "$dest" "$url" && { touch "$dest.done"; return; }
    echo "curl failed (attempt $i), retrying in 60s"; sleep 60
  done
  echo "giving up on $url"; return 1
}
untar() {  # tarball destdir ; -m: stamp extracted files with NOW (old mtimes get swept from scrubbed)
  local tb=$1 dst=$2
  [ -f "$tb.extracted" ] && { echo "skip extract $(basename "$tb")"; return; }
  echo "$(date +%T) extract $(basename "$tb") -> $dst"
  tar -xzmf "$tb" -C "$dst"
  touch "$tb.extracted"
  rm -f "$tb"   # tarball is regenerable; keep only the extracted files + markers
}

# Annotations
fetch "$BASE/val/zhiyuan_objv2_val.json" "$ANN/zhiyuan_objv2_val.json"
fetch "$BASE/train/zhiyuan_objv2_train.tar.gz" "$RAW/zhiyuan_objv2_train.tar.gz"
untar "$RAW/zhiyuan_objv2_train.tar.gz" "$ANN"

# Images
for p in $VAL_PATCHES; do
  fetch "$BASE/val/images/v2/patch$p.tar.gz" "$RAW/val_patch$p.tar.gz"
  untar "$RAW/val_patch$p.tar.gz" "$IMG/val"
done
for p in $TRAIN_PATCHES; do
  fetch "$BASE/train/patch$p.tar.gz" "$RAW/train_patch$p.tar.gz"
  untar "$RAW/train_patch$p.tar.gz" "$IMG/train"
done

chmod -R g+rX "$O365_DIR"
echo "$(date +%T) done"; du -sh "$O365_DIR"/*
