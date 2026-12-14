#!/bin/bash
#SBATCH --job-name=o365-cand
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
# Loads the full train annotation JSON once (big), then selects candidates.
set -euo pipefail
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh
# stdlib-only step: base python, no dependency on the twvp env
PY="/mmfs1/sw/miniforge3/25.9.1-0/bin/python3"
# unit tests first (stdlib-only runner; pytest lives in the env)
$PY -c "import tests.test_format as a, tests.test_verify as b; fs=[(n,f) for m in (a,b) for n,f in vars(m).items() if n.startswith('test_')]; [f() for _,f in fs]; print(len(fs), 'tests passed')"
C=$O365_DIR/candidates
[ -f $O365_DIR/subset_val.json ] || $PY -m twvp.o365.candidates subset \
  --ann $O365_DIR/annotations/zhiyuan_objv2_val.json --images $O365_DIR/images/val --out $O365_DIR/subset_val.json
[ -f $O365_DIR/subset_train.json ] || $PY -m twvp.o365.candidates subset \
  --ann $O365_DIR/annotations/zhiyuan_objv2_train.json --images $O365_DIR/images/train --out $O365_DIR/subset_train.json
$PY -m twvp.o365.candidates select --subset $O365_DIR/subset_train.json --split train \
  --n 18000 --holdout 650 --out $C
$PY -m twvp.o365.candidates select --subset $O365_DIR/subset_val.json --split test \
  --n 1300 --out $C
