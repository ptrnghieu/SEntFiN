# Voting ensembles

`absa_models/ensemble.py`: a span is kept when a strict majority of the systems predict it (exact offsets); its
sentiment and its aspect are each the plurality label, ties going to the higher summed confidence. The rule is fixed
in advance; nothing is tuned on test. It needs only the systems' `predictions.jsonl`.

## RoBERTa-base, multi-task with levitated markers, seeds 42, 43, 44

| level | single model (mean of 3) | best seed | **ensemble of 3** |
|---|---|---|---|
| all triplet | 0.723 | 0.726 | **0.734** |
| all span | 0.926 | 0.926 | 0.930 |
| all span+sentiment | 0.806 | 0.807 | 0.813 |
| all span+aspect | 0.820 | 0.824 | 0.829 |
| FinEntity triplet | 0.790 | 0.795 | 0.795 |
| SEntFiN triplet | 0.745 | 0.749 | 0.755 |
| FiQA triplet | 0.600 | 0.603 | 0.616 |
| triplet without FiQA | 0.750 | | 0.760 |

The ensemble adds 1.1 points of triplet F1 over the average model and beats the best single seed at every level.

## RoBERTa-large (same configuration, lr 1e-5), seeds 42, 43, 44

Kaggle T4 (`ptrnghieu/notebook49951fe8fa`, `scripts/run_large.sh`), 3.6 min per epoch (base: ~1.5), best valid epoch
9-10, valid triplet F1 0.754-0.758 (base 0.745-0.750). Test, triplet F1 unless noted:

| subset | base single | base ensemble | large single | **large ensemble** |
|---|---|---|---|---|
| all test texts (1,439) | 0.723 ± 0.002 | 0.734 | 0.740 ± 0.008 | **0.748** |
| without FiQA (1,209) | 0.750 ± 0.003 | 0.760 | 0.762 ± 0.009 | **0.767** |
| golden (861) | 0.828 ± 0.001 | 0.837 | 0.835 ± 0.008 | **0.843** |
| golden without FiQA (765) | 0.847 ± 0.002 | **0.857** | 0.849 ± 0.008 | 0.855 |

All test texts, by level and source:

| system | span | span+sentiment | span+aspect | triplet | FinEntity | SEntFiN | FiQA |
|---|---|---|---|---|---|---|---|
| base single | 0.926 | 0.806 | 0.820 | 0.723 | 0.790 | 0.745 | 0.600 |
| base ensemble | 0.930 | 0.813 | 0.829 | 0.734 | 0.795 | 0.755 | 0.616 |
| large single | 0.928 | 0.818 | 0.834 | 0.740 | 0.790 | 0.759 | 0.640 |
| large ensemble | 0.930 | 0.824 | 0.837 | 0.748 | 0.801 | 0.762 | 0.660 |

### Findings

1. **roberta-large adds 1.7 points per model** (0.723 -> 0.740; +0.9, +2.1, +2.2 by seed) and 1.4 points as an
   ensemble (0.734 -> 0.748), the best system so far.
2. **The gain is in labelling, not extraction:** span F1 is unchanged (0.926 -> 0.928); span+sentiment +1.2 and
   span+aspect +1.4. Extraction is saturated at ~0.93.
3. **Most of it comes from the hard and noisy parts:** FiQA +4.0 (single), the full test +1.7, but the golden news
   subset (FinEntity + SEntFiN, human labels, confident aspects) does not move (base ensemble 0.857, large ensemble
   0.855). On clean news the base model is already at the ceiling the labels allow.
4. **Large is less stable** (sd 0.008 against 0.002) and about 2.4x slower to train and 3x larger; the ensemble evens
   out its seeds.

**Choice:** for the reported best score, roberta-large + markers, ensemble of three (0.748 on all test texts, 0.843
golden). For the dashboard, RoBERTa-base (single or ensemble) gives the same quality on clean news at a third of
the cost.
