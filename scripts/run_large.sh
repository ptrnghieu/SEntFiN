#!/usr/bin/env bash
# (b) the chosen multi-task configuration (--soft --markers) on a larger encoder, several seeds, then
# (c) a voting ensemble of those seeds (absa_models/ensemble.py: span kept by a majority, labels by plurality).
# Default roberta-large with lr 1e-5 (3e-5 is often unstable for large encoders). About 50-60 min per run on a T4.
# Results: runs/large/multitask/<tag>-s<seed>/, the ensemble in runs/large/ensemble-<tag>/,
# mean ± sd in runs/large/SEEDS.md. Checkpoints (1.4 GB each) are deleted: the ensemble uses predictions only.
# If a T4 runs out of memory: BATCH=8 bash scripts/run_large.sh
set -euo pipefail
M=${MODEL:-roberta-large}
SEEDS=${SEEDS:-"42 43 44"}
EPOCHS=${EPOCHS:-10}
LR=${LR:-1e-5}
BATCH=${BATCH:-16}
R=runs/large
T=$(python -c "from absa_models.common import model_tag; print(model_tag('$M'))")
for S in $SEEDS; do
  echo "=== $M seed $S"
  python -m absa_models.multitask --model $M --seed $S --soft --markers --epochs $EPOCHS --lr $LR \
    --batch-size $BATCH --out $R/multitask/$T-s$S
  [ "${KEEP_CHECKPOINTS:-0}" = 1 ] || find $R -name best.pt -delete
  python -m absa_models.aggregate $R
done
PREDS=$(ls $R/multitask/$T-s*/predictions.jsonl)
if [ "$(echo "$PREDS" | wc -l)" -ge 2 ]; then
  # shellcheck disable=SC2086
  python -m absa_models.ensemble --pred $PREDS --out $R/ensemble-$T
fi
