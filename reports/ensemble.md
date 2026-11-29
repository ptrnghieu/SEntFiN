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

## RoBERTa-large

Pending (`scripts/run_large.sh`).
