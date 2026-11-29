"""Re-vote uncertain aspect labels with more LLM runs (and measure the LLM's own consistency).

The original aspect labels come from one run (`gpt-6-luna`, reasoning effort `low`). Pairs it labelled with
`medium` or `low` confidence are the ambiguous ones (the model matches them 63% of the time, against 94% for `high`).
This module labels them again at reasoning effort `medium` and `high`, plus a random sample of `high`-confidence
test pairs as a consistency check, and derives:

* `vote_label` (majority of the three runs; the original label breaks a three-way tie),
* `vote_share` per category (the soft aspect label),
* agreement statistics: how often the runs agree, by original confidence.

    python -m absa_data.aspect_votes run        # LLM calls, cached in annotations/aspect_votes/
    python -m absa_data.aspect_votes analyze    # -> annotations/aspect_votes/votes.csv, reports/aspect_votes.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .annotate import ASPECT_TASK, Annotator, latest_labels, make_client

SOURCES = ("sentfin", "fiqa", "finentity")
EFFORTS = ("medium", "high")
MODEL = "gpt-6-luna"
OUT = Path("annotations/aspect_votes")


def select_pairs(processed: Path, sample_high: int = 600, seed: int = 7) -> pd.DataFrame:
    frames = [pd.read_parquet(processed / s / "pairs.parquet") for s in SOURCES]
    pairs = pd.concat(frames, ignore_index=True)
    pairs = pairs[pairs["aspect"].notna()]
    uncertain = pairs[pairs["aspect_confidence"].isin(["medium", "low"])].assign(selection="uncertain")
    high_test = pairs[(pairs["aspect_confidence"] == "high") & (pairs["split"] == "test")]
    check = high_test.sample(n=min(sample_high, len(high_test)), random_state=seed).assign(selection="high_check")
    return pd.concat([uncertain, check], ignore_index=True)


def path_for(effort: str) -> Path:
    return OUT / f"aspect_{MODEL}_{effort}.jsonl"


def run(processed: Path, workers: int = 6) -> None:
    sel = select_pairs(processed)
    OUT.mkdir(parents=True, exist_ok=True)
    sel[["uid", "source", "split", "aspect", "aspect_confidence", "selection"]].to_csv(OUT / "selection.csv", index=False)
    print(f"{len(sel)} pairs: {sel['selection'].value_counts().to_dict()}")
    client = make_client()
    for effort in EFFORTS:
        stats = Annotator(client, model=MODEL, reasoning_effort=effort, task=ASPECT_TASK).run(
            sel, path_for(effort), workers=workers)
        print(effort, {k: stats.get(k) for k in ("pairs_labelled", "pairs_failed", "input_tokens", "output_tokens",
                                                 "reasoning_tokens", "seconds")})


def votes(processed: Path) -> pd.DataFrame:
    sel = pd.read_csv(OUT / "selection.csv")
    df = sel.rename(columns={"aspect": "aspect_low", "aspect_confidence": "confidence_low"})
    for effort in EFFORTS:
        lab = latest_labels(path_for(effort), ASPECT_TASK.version)[["uid", "aspect", "confidence"]]
        df = df.merge(lab.rename(columns={"aspect": f"aspect_{effort}", "confidence": f"confidence_{effort}"}),
                      on="uid", how="left")
    runs = ["aspect_low"] + [f"aspect_{e}" for e in EFFORTS]

    def tally(r):
        got = [r[c] for c in runs if isinstance(r[c], str)]
        c = Counter(got)
        top = max(c.values())
        winners = [a for a, n in c.items() if n == top]
        label = r["aspect_low"] if r["aspect_low"] in winners else winners[0]
        return pd.Series({"n_votes": len(got), "vote_label": label, "vote_top": top,
                          "vote_share": json.dumps({a: round(n / len(got), 3) for a, n in c.items()})})

    return pd.concat([df, df.apply(tally, axis=1)], axis=1)


def analyze(processed: Path) -> str:
    df = votes(processed)
    df.to_csv(OUT / "votes.csv", index=False)
    full = df[df["n_votes"] == 3]
    lines = ["# Aspect re-votes: LLM consistency on uncertain labels\n",
             f"Model `{MODEL}`, aspect prompt `{ASPECT_TASK.version}`. Original run: reasoning effort `low`; re-runs: "
             f"{', '.join(f'`{e}`' for e in EFFORTS)}. {len(full)} of {len(df)} pairs have all three votes.\n",
             "| selection | pairs | all 3 agree | 2 of 3 | all differ | original = majority | same level-1 group (all 3) |",
             "|---|---|---|---|---|---|---|"]
    for sel_name, g in full.groupby("selection"):
        l1 = g.apply(lambda r: len({str(r[c]).split("/")[0] for c in ("aspect_low", "aspect_medium", "aspect_high")}) == 1,
                     axis=1)
        lines.append(f"| {sel_name} | {len(g)} | {(g['vote_top'] == 3).mean():.1%} | {(g['vote_top'] == 2).mean():.1%} | "
                     f"{(g['vote_top'] == 1).mean():.1%} | {(g['vote_label'] == g['aspect_low']).mean():.1%} | "
                     f"{l1.mean():.1%} |")
    pair_agree = []
    for a, b in (("aspect_low", "aspect_medium"), ("aspect_low", "aspect_high"), ("aspect_medium", "aspect_high")):
        for sel_name, g in full.groupby("selection"):
            pair_agree.append(f"| {a[7:]} vs {b[7:]} | {sel_name} | {(g[a] == g[b]).mean():.1%} |")
    lines += ["", "Pairwise agreement between runs:\n", "| runs | selection | agreement |", "|---|---|---|"] + pair_agree
    changed = full[(full["selection"] == "uncertain") & (full["vote_label"] != full["aspect_low"])]
    lines += ["", f"Uncertain pairs whose majority label differs from the original: {len(changed)} "
                  f"({len(changed) / max(1, (full['selection'] == 'uncertain').sum()):.1%}).", "",
              "Most frequent changes (original -> majority):\n", "| original | majority | pairs |", "|---|---|---|"]
    for (a, b), n in Counter(zip(changed["aspect_low"], changed["vote_label"])).most_common(12):
        lines.append(f"| {a} | {b} | {n} |")
    text = "\n".join(lines) + "\n"
    Path("reports/aspect_votes.md").write_text(text, encoding="utf-8")
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(Path(args.processed), args.workers)
    else:
        print(analyze(Path(args.processed)))


if __name__ == "__main__":
    main()
