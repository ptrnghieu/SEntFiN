# Aspect re-votes: LLM consistency on uncertain labels

Model `gpt-6-luna`, aspect prompt `v1-6a74660b`. Original run: reasoning effort `low`; re-runs: `medium`, `high`. 4558 of 4558 pairs have all three votes.

| selection | pairs | all 3 agree | 2 of 3 | all differ | original = majority | same level-1 group (all 3) |
|---|---|---|---|---|---|---|
| high_check | 600 | 97.0% | 3.0% | 0.0% | 98.8% | 97.8% |
| uncertain | 3958 | 67.8% | 30.1% | 2.1% | 83.4% | 78.1% |

Pairwise agreement between runs:

| runs | selection | agreement |
|---|---|---|
| low vs medium | high_check | 98.5% |
| low vs medium | uncertain | 74.9% |
| low vs high | high_check | 97.3% |
| low vs high | uncertain | 74.2% |
| medium vs high | high_check | 98.2% |
| medium vs high | uncertain | 84.4% |

Uncertain pairs whose majority label differs from the original: 658 (16.6%).

Most frequent changes (original -> majority):

| original | majority | pairs |
|---|---|---|
| Corporate/Strategy & Operations | Corporate/Financial Results | 32 |
| Other | Stock/Outlook & Recommendations | 27 |
| Market/Bonds & Rates | Corporate/Capital & Dividends | 17 |
| Other | Economy/Regulation & Government Policy | 17 |
| Economy/Macroeconomy & Trade | Market/Equity Market | 15 |
| Corporate/Financial Results | Corporate/Strategy & Operations | 14 |
| Other | Market/Funds & Flows | 13 |
| Other | Corporate/Strategy & Operations | 12 |
| Corporate/Strategy & Operations | Corporate/M&A & Stakes | 12 |
| Stock/Price Movement | Stock/Outlook & Recommendations | 11 |
| Corporate/M&A & Stakes | Stock/Trading Activity & Ownership | 10 |
| Market/Bonds & Rates | Economy/Monetary Policy | 10 |

## Effect on the test scores (mean over three seeds)

448 of the re-voted pairs are in the test split; the majority label differs from the original for 76 of them.

| system | gold = original labels | gold = majority labels |
|---|---|---|
| mark | 0.723 triplet / 0.820 span+aspect | 0.729 / 0.825 |
| base | 0.719 / 0.817 | 0.721 / 0.820 |
| pipeline | 0.709 / 0.810 | 0.715 / 0.815 |

On the uncertain test pairs whose span the model finds, the models' aspect matches the original label 62-64% of the
time, each re-run 62-64%, and the majority 65-66%: about 10-20 points below how often the LLM runs agree with each
other there (74-84%).

## Reading

* `high`-confidence labels are stable (97% of pairs get the same label in all three runs).
* The uncertain 19% are ambiguous in themselves: all three runs agree on only 68% of them, and the LLM still marks
  60% of them `medium` when it thinks longer. Two runs agree with each other 74-84% of the time.
* Aspect ceiling for a model that learns the LLM's labels: about 0.81 x 0.97 + 0.19 x 0.78 ≈ 0.93 agreement on
  pairs whose span is found; the models are at about 0.89. Aspect therefore leaves at most ~4 points of triplet F1.
* Majority labels move the test scores by only 0.2-0.6 points: re-voting improves the labels a little, but most of
  the ~10-point gap to the clean subset (`reports/ceiling_analysis.md`) comes from elsewhere: LLM-made targets and
  sentiment, mixed-polarity sentences and the neutral boundary.
