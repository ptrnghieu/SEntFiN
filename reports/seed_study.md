# Seed study: pipeline vs multi-task (RoBERTa-base, 3 seeds)

Kaggle T4, 2026-11-28, `scripts/run_seeds.sh`, seeds 42, 43, 44. Test split, exact-span micro F1, mean ± sd over
seeds. Pipeline = extractor -> sentiment (soft, class weights) -> aspect, the pair classifiers with up to 10 epochs.
Multi-task = `absa_models/multitask.py --soft`, 10 epochs (e10) or 20 epochs with patience 4 (e20).

| system | variant | seeds | all triplet · f1 | all span+sentiment · f1 | all span+aspect · f1 | all span · f1 | finentity triplet · f1 | finentity span+sentiment · f1 | sentfin triplet · f1 | fiqa triplet · f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| multitask | e10 | 3 | 0.717 ± 0.006 | 0.803 ± 0.009 | 0.813 ± 0.002 | 0.923 ± 0.003 | 0.782 ± 0.005 | 0.906 ± 0.008 | 0.739 ± 0.009 | 0.599 ± 0.005 |
| multitask | e20 | 3 | 0.712 ± 0.013 | 0.793 ± 0.009 | 0.818 ± 0.011 | 0.920 ± 0.003 | 0.773 ± 0.034 | 0.900 ± 0.017 | 0.740 ± 0.012 | 0.569 ± 0.009 |
| pipeline | - | 3 | 0.709 ± 0.011 | 0.793 ± 0.008 | 0.810 ± 0.012 | 0.917 ± 0.009 | 0.771 ± 0.026 | 0.884 ± 0.008 | 0.737 ± 0.010 | 0.566 ± 0.013 |

## Per seed: all triplet F1

| system | variant | s42 | s43 | s44 |
|---|---|---|---|---|
| multitask | e10 | 0.711 | 0.722 | 0.719 |
| multitask | e20 | 0.718 | 0.720 | 0.697 |
| pipeline | - | 0.698 | 0.709 | 0.720 |

## Paired by seed: multi-task e10 minus pipeline

| metric | s42 | s43 | s44 | mean |
|---|---|---|---|---|
| all triplet | +0.013 | +0.013 | -0.001 | +0.008 |
| FiQA triplet | +0.048 | +0.032 | +0.018 | **+0.033** |
| FinEntity span+sentiment | +0.020 | +0.017 | +0.029 | **+0.022** |
| FinEntity triplet | +0.036 | -0.009 | +0.008 | +0.012 |
| SEntFiN triplet | +0.001 | +0.010 | -0.006 | +0.002 |

## Findings

1. **Multi-task is at least as good as the pipeline, with one model instead of three.** On all texts it leads by
   0.8 points on average (0.717 ± 0.006 vs 0.709 ± 0.011), ahead in 2 of 3 seeds and level in the third: within the
   seed spread, so "on par" is the safe claim for the overall score.
2. **Where it wins, it wins in every seed:** FiQA triplet +3.3 points (+1.8 to +4.8) and FinEntity span+sentiment
   +2.2 (+1.7 to +2.9). Short social-media posts (FiQA) gain most.
3. **Multi-task is more stable:** sd 0.006 against 0.011 for the pipeline on all-text triplet F1.
4. **20 epochs do not help** (0.712 ± 0.013, and worse on FiQA: 0.569 vs 0.599). Its best valid score is lower in
   every seed (0.737-0.740 vs 0.744-0.746). With the linear schedule the learning rate only reaches zero at the last
   epoch, so the earlier "still improving at epoch 10" was the decay, not under-training. Keep 10 epochs.
