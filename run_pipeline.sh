#!/usr/bin/env bash
# Reproduces: raw tables -> events/profiles -> tokens -> pretrained model -> embeddings.
# Run inside the pq-env virtualenv (python 3.11, torch, pragmatiq installed from dynamiq-ai/pragmatiq v1.1.0).
set -euo pipefail

RAW=~/project/raw
WORK=/opt/dlami/nvme/hansraj.singh
NOW=2027-10-01          # cut date: events after it are dropped
export TMPDIR=$WORK/tmp; mkdir -p "$TMPDIR"

# 1. intake: client tables -> events.parquet + profiles.parquet
python -m intake.cli --device cpu check "$RAW" --mapping mapping.yaml --now $NOW --out $WORK/quality_report.json
python -m intake.cli --device cpu run   "$RAW" --mapping mapping.yaml --now $NOW --out $WORK/intake_cut

# 2. pragmatiq: validate, tokenize, pretrain, embed
pragmatiq validate $WORK/intake_cut
pragmatiq tokenize $WORK/intake_cut --out $WORK/tokenized_cut --n-workers 4
pragmatiq pretrain $WORK/tokenized_cut --name run_cut --model-size small --config auto --runs-root $WORK/runs
pragmatiq embed    $WORK/tokenized_cut --run $WORK/runs/run_cut --out $WORK/embeddings_cut.parquet
