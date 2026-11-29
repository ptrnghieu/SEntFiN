# Where the triplet F1 stops at 0.72-0.75

Model: RoBERTa-base multi-task with levitated markers (`mark`), three seeds (42, 43, 44), test split;
predictions from `runs/ablation/multitask/mark-s*/`. "Acc | span" = accuracy on the gold targets whose span was
found exactly.

## 1. Three steps multiply

| subset | span recall | sentiment acc \| span | aspect acc \| span | triplet recall |
|---|---|---|---|---|
| SEntFiN, human targets | 0.955 | 0.894 | 0.913 | 0.786 |

0.955 x 0.894 x 0.913 ≈ 0.78: every step is near or above 0.9, the product is not.

## 2. Part of the gold is ambiguous or LLM-made

| gold triplets | share | aspect acc \| span | triplet recall |
|---|---|---|---|
| aspect labelled by the LLM with `high` confidence | 81% | 0.941 | 0.795 |
| aspect labelled by the LLM with `medium` confidence | 19% | 0.630 | 0.450 |
| sentiment from human annotators | 79% | (sentiment 0.888) | 0.767 |
| sentiment from the LLM (LLM-added targets) | 21% | (sentiment 0.795) | 0.577 |
| SEntFiN, LLM-added targets (296 per seed) | | span recall 0.788 | 0.564 |

## 3. Exact span matching

Triplet F1 0.723 with exact spans, 0.748 when an overlapping span counts.

## 4. Genuinely harder sentences

| | sentiment acc \| span | triplet recall |
|---|---|---|
| sentences whose targets differ in polarity (34% of triplets) | 0.811 | 0.652 |
| other sentences | 0.900 | 0.767 |
| one target | | 0.799 |
| two or more targets | | 0.694 |

## 5. The clean subset (A1)

Test texts whose gold triplets are **all** human targets with human sentiment and a `high`-confidence aspect:
861 of 1,439 texts (SEntFiN 677, FiQA 96, FinEntity 88), 1,140 triplets. Precision stays meaningful because every
gold triplet of these texts is trusted. Mean over three seeds:

| system | subset | span | span+sentiment | span+aspect | triplet | triplet (aspect L1) |
|---|---|---|---|---|---|---|
| mark | full | 0.926 | 0.806 | 0.820 | 0.723 | 0.757 |
| mark | **clean** | 0.945 | 0.861 | 0.905 | **0.828** | 0.845 |
| base | full | 0.922 | 0.801 | 0.817 | 0.719 | 0.754 |
| base | clean | 0.944 | 0.857 | 0.903 | 0.821 | 0.839 |
| pipeline | full | 0.917 | 0.793 | 0.810 | 0.709 | 0.745 |
| pipeline | clean | 0.936 | 0.846 | 0.894 | 0.811 | 0.831 |

Clean subset by source (mark): FinEntity 0.866, SEntFiN 0.843, FiQA 0.631.

On trusted labels the same models score about 10 points higher. That gap mixes two things: noisy or LLM-made gold,
and sentences that are harder in themselves (an LLM is confident exactly when a sentence is clear). The aspect
re-votes (`reports/aspect_votes.md`) separate part of it: how often the LLM disagrees with itself on the uncertain
labels.

## 6. Aspect re-votes (B4)

Details: `reports/aspect_votes.md`. The uncertain aspect labels are genuinely ambiguous (three LLM runs agree on 68%
of them, against 97% for `high`-confidence labels); majority labels change 76 test aspects and move triplet F1 by
only +0.2 to +0.6. Aspect accounts for at most ~4 points of the gap; the rest is LLM-made targets and sentiment,
sentences with targets of opposite polarity, and the neutral boundary.

