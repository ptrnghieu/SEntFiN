# Hyperparameter sweep for the multi-task model with levitated markers

RoBERTa-base, `--soft --markers`, 10 epochs, seeds 42 and 43 (Kaggle T4, notebook `ptrnghieu/notebook49951fe8fa`,
`scripts/run_hparams.sh`). `ref` is the ablation's `mark` run (same seeds). Configurations are compared on the
**valid** triplet F1; test is shown only to report the chosen one. Mean ± sd over the two seeds.

| config | lr | head lr | other | **valid triplet** | test triplet | test span+sentiment | test span+aspect | test FiQA triplet | test triplet without FiQA |
|---|---|---|---|---|---|---|---|---|---|
| ref | 3e-5 | = lr | | **0.748 ± 0.003** | 0.724 ± 0.002 | 0.806 ± 0.002 | 0.822 ± 0.003 | 0.601 ± 0.003 | 0.751 ± 0.004 |
| hlr | 3e-5 | 1e-3 | | 0.746 ± 0.005 | 0.722 ± 0.001 | 0.805 ± 0.002 | 0.821 ± 0.001 | 0.581 ± 0.002 | 0.753 ± 0.001 |
| lr2 | 2e-5 | 1e-3 | | 0.746 ± 0.002 | 0.727 ± 0.008 | 0.806 ± 0.005 | 0.822 ± 0.006 | 0.607 ± 0.023 | 0.753 ± 0.004 |
| bs32 | 3e-5 | 1e-3 | batch 32 | 0.746 ± 0.002 | 0.723 ± 0.001 | 0.808 ± 0.002 | 0.818 ± 0.000 | 0.597 ± 0.012 | 0.751 ± 0.001 |
| lams | 3e-5 | 1e-3 | λ sentiment 2 | 0.742 ± 0.003 | 0.718 ± 0.006 | 0.804 ± 0.005 | 0.820 ± 0.005 | 0.579 ± 0.004 | 0.749 ± 0.007 |
| lr5 | 5e-5 | 1e-3 | | 0.739 ± 0.001 | 0.726 ± 0.001 | 0.809 ± 0.001 | 0.822 ± 0.002 | 0.598 ± 0.017 | 0.755 ± 0.005 |

## Findings

1. **No configuration beats the reference on valid** (0.739-0.748 against 0.748); on test all six lie within
   0.718-0.727, inside the run-to-run spread. The model is insensitive to these settings: the default recipe is
   already near its optimum for this data.
2. **A separate head learning rate does not help** now that the CRF and the heads train for 10 epochs (hlr 0.746
   vs 0.748); it lowers FiQA in both seeds (0.581 vs 0.601).
3. **Weighting sentiment twice hurts slightly** (valid 0.742, test 0.718), so the sentiment errors are not for lack of
   gradient signal.
4. Every run peaks at epoch 9-10 on valid; with the linear schedule this is the learning-rate decay, as in the
   seed study.

**Choice:** keep the defaults (lr 3e-5, no head learning rate, batch 16, λ = 1). Further gains have to come from the
encoder (size), ensembling, or the labels, not from these hyperparameters.
