# Ablation of the multi-task options (RoBERTa-base, 3 seeds)

Kaggle T4, 2026-11-28, `scripts/run_ablation.sh` (10 epochs, `--soft`), seeds 42, 43, 44
(notebooks `ptrnghieu/ablation-s42`, `ptrnghieu/ablation-s43`, `njdsadas/ablation-s44`). Test split, exact-span
micro F1, mean ± sd over seeds. Each variant adds one option to `base`.

| variant | option | all triplet | span+sentiment | span+aspect | triplet (aspect L1) | FinEntity triplet | SEntFiN triplet | FiQA triplet |
|---|---|---|---|---|---|---|---|---|
| base | | 0.719 ± 0.004 | 0.801 ± 0.005 | 0.817 ± 0.005 | 0.754 ± 0.006 | 0.779 ± 0.006 | 0.740 ± 0.007 | **0.607 ± 0.008** |
| mark | (12) levitated markers | **0.723 ± 0.002** | **0.806 ± 0.001** | **0.820 ± 0.004** | **0.757 ± 0.004** | **0.790 ± 0.005** | **0.745 ± 0.004** | 0.600 ± 0.003 |
| conf | (11) confidence-weighted aspects | 0.719 ± 0.004 | 0.800 ± 0.004 | 0.819 ± 0.001 | 0.754 ± 0.005 | 0.784 ± 0.017 | 0.741 ± 0.005 | 0.600 ± 0.011 |
| hier | (8) two-level aspect head | 0.717 ± 0.006 | 0.797 ± 0.006 | 0.815 ± 0.002 | 0.753 ± 0.006 | 0.778 ± 0.012 | 0.741 ± 0.005 | 0.588 ± 0.013 |
| sent | (10) sentence vector for aspects | 0.702 ± 0.021 | 0.788 ± 0.013 | 0.813 ± 0.009 | 0.739 ± 0.014 | 0.746 ± 0.023 | 0.725 ± 0.017 | 0.591 ± 0.048 |
| ord | (5) ordinal sentiment | invalid | | | | | | |
| all | all five | invalid | | | | | | |

**ord and all are invalid:** all three notebooks ran before the fix of the ordinal head (commit 46bd040). The cut
points started too close together, so neutral could never win the argmax and no neutral was predicted in any seed.
They have to be rerun.

## Findings

1. **Levitated markers are the only option that helps, and only slightly:** +0.4 triplet F1 on average (0.0, +0.6,
   +0.6 by seed), with span+sentiment up in all three seeds (+0.4, +0.1, +1.0), FinEntity triplet +1.1, and the
   lowest spread of all variants (sd 0.002). The gain is where markers were meant to act (a target-specific
   representation for sentiment), but it is small next to the seed spread.
2. **The two-level aspect head does not help** over three seeds (-0.2), although seed 44 alone suggested +0.9;
   it cuts cross-group aspect errors only a little (427 -> 408 over three seeds, while all aspect errors stay at
   about 755) and is worse on FiQA in every seed (-1.9).
3. **Confidence weighting changes nothing** measurable (0.719 vs 0.719).
4. **The sentence vector hurts** (-1.7 on average, worse on span+sentiment in all three seeds) and makes training
   unstable (sd 0.021).
5. **Single-seed results misled twice here** (hier on seed 44; the earlier "20 epochs" reading): decisions need the
   three-seed means.
6. Aspect errors barely move with any aspect option. The aspect labels are LLM labels, so part of the remaining
   error is label noise that no head change can remove.
