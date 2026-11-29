#!/usr/bin/env bash
# Hyperparameter sweep for the chosen multi-task configuration (--soft --markers), one encoder, several seeds.
#   hlr   lr 3e-5, head-lr 1e-3 (tagger, CRF and span heads learn faster)
#   lr2   lr 2e-5, head-lr 1e-3
#   lr5   lr 5e-5, head-lr 1e-3
#   lams  lr 3e-5, head-lr 1e-3, lambda_sentiment 2
#   bs32  lr 3e-5, head-lr 1e-3, batch size 32
# The reference (lr 3e-5, no head-lr) is the ablation's `mark` run: runs/ablation/multitask/mark-s<seed>.
# Choose the configuration on the VALID triplet F1 (runs/hparams/SEEDS.md, "valid" table), not on test.
# Results: runs/hparams/multitask/<config>-s<seed>/. About 17-20 min per run for RoBERTa-base on a T4.
# Fewer: CONFIGS="hlr lr5" SEEDS="42" bash scripts/run_hparams.sh
set -euo pipefail
M=${MODEL:-roberta-base}
SEEDS=${SEEDS:-"42 43"}
EPOCHS=${EPOCHS:-10}
CONFIGS=${CONFIGS:-"hlr lr2 lr5 lams bs32"}
R=runs/hparams
declare -A FLAGS=(
  [hlr]="--lr 3e-5 --head-lr 1e-3"
  [lr2]="--lr 2e-5 --head-lr 1e-3"
  [lr5]="--lr 5e-5 --head-lr 1e-3"
  [lams]="--lr 3e-5 --head-lr 1e-3 --lambda-sentiment 2"
  [bs32]="--lr 3e-5 --head-lr 1e-3 --batch-size 32"
)
for S in $SEEDS; do
  for C in $CONFIGS; do
    echo "=== $M $C seed $S"
    # shellcheck disable=SC2086
    python -m absa_models.multitask --model $M --seed $S --soft --markers --epochs $EPOCHS ${FLAGS[$C]} \
      --out $R/multitask/$C-s$S
    [ "${KEEP_CHECKPOINTS:-0}" = 1 ] || find $R -name best.pt -delete
  done
  python -m absa_models.aggregate $R   # partial table after every seed
done
