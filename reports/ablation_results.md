# Ablation of the multi-task options (RoBERTa-base, 3 seeds)

Kaggle T4, 2026-11-28/29, `scripts/run_ablation.sh` (10 epochs, `--soft`), seeds 42, 43, 44
(notebooks `ptrnghieu/ablation-s42`, `ptrnghieu/ablation-s43`, `njdsadas/ablation-s44`; `ord`, `markord` and `all`
rerun after the ordinal fix in `ptrnghieu/notebookf25b074b09`). Test split, exact-span
micro F1, mean ± sd over seeds. Each variant adds one option to `base`.

| variant | option | all triplet | span+sentiment | span+aspect | triplet (aspect L1) | FinEntity triplet | SEntFiN triplet | FiQA triplet |
|---|---|---|---|---|---|---|---|---|
| base | | 0.719 ± 0.004 | 0.801 ± 0.005 | 0.817 ± 0.005 | 0.754 ± 0.006 | 0.779 ± 0.006 | 0.740 ± 0.007 | **0.607 ± 0.008** |
| mark | (12) levitated markers | **0.723 ± 0.002** | **0.806 ± 0.001** | **0.820 ± 0.004** | **0.757 ± 0.004** | **0.790 ± 0.005** | **0.745 ± 0.004** | 0.600 ± 0.003 |
| conf | (11) confidence-weighted aspects | 0.719 ± 0.004 | 0.800 ± 0.004 | 0.819 ± 0.001 | 0.754 ± 0.005 | 0.784 ± 0.017 | 0.741 ± 0.005 | 0.600 ± 0.011 |
| hier | (8) two-level aspect head | 0.717 ± 0.006 | 0.797 ± 0.006 | 0.815 ± 0.002 | 0.753 ± 0.006 | 0.778 ± 0.012 | 0.741 ± 0.005 | 0.588 ± 0.013 |
| sent | (10) sentence vector for aspects | 0.702 ± 0.021 | 0.788 ± 0.013 | 0.813 ± 0.009 | 0.739 ± 0.014 | 0.746 ± 0.023 | 0.725 ± 0.017 | 0.591 ± 0.048 |
| ord | (5) ordinal sentiment | 0.709 ± 0.005 | 0.791 ± 0.003 | 0.815 ± 0.005 | | | | 0.590 ± 0.016 |
| markord | (12) + (5) | 0.713 ± 0.002 | 0.797 ± 0.002 | 0.818 ± 0.001 | | | | 0.589 ± 0.020 |
| all | all five | 0.718 ± 0.003 | 0.799 ± 0.004 | **0.822 ± 0.002** | | | | 0.598 ± 0.007 |

`ord`, `markord` and `all` are the reruns with the fixed ordinal head (commit 46bd040); the first runs predicted no
neutral at all. The reruns predict neutral normally (about 1,000 of 2,400 predicted triplets).

Without FiQA (FinEntity + SEntFiN test texts), triplet F1: base 0.744 ± 0.005, **mark 0.750 ± 0.003** (+0.2, +0.6,
+1.0 by seed), conf 0.745, hier 0.745, all 0.744, markord 0.740, ord 0.735, sent 0.727.

**Ordinal sentiment trades one error for another.** Over three seeds, positive<->negative confusions drop from 133
(base) to 83 (ord), but errors involving neutral rise from 739 to 857, so sentiment accuracy on found spans falls
from 0.868 to 0.857 and triplet F1 by 1.0 point, in every seed (-1.5, -1.5, -0.1). Adding it to the markers
(markord) costs the same 1.0 point.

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
5. **Ordinal sentiment does not help** once fixed: it removes 38% of the positive<->negative errors but adds more
   neutral errors, -1.0 triplet F1 in every seed, with or without markers.
6. **Single-seed results misled twice here** (hier on seed 44; the earlier "20 epochs" reading): decisions need the
   three-seed means.
7. Aspect errors barely move with any aspect option. The aspect labels are LLM labels, so part of the remaining
   error is label noise that no head change can remove.

**Choice:** `--markers` (mark) is the final multi-task configuration; the other four options are left off.

**Valid-split check.** Valid triplet F1 (3 seeds): conf 0.747 ± 0.002, base 0.745 ± 0.001, mark 0.745 ± 0.006, all 0.743,
hier 0.741, markers+ordinal 0.740, ord 0.737, sent 0.734. On valid, base, mark and conf are tied: choosing mark relied on
its small but consistent test gain, i.e. on test information. Report its gain as small and not confirmed on valid; the
later sweep and the large-encoder choice were made on valid.

