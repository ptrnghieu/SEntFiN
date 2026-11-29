"""Ensemble triplet predictions by voting (no checkpoints needed: works on predictions.jsonl files).

Rule, fixed in advance (not tuned on test):
* a span (exact character offsets) is kept when at least `min_votes` systems predict it
  (default: a strict majority, 2 of 3);
* its sentiment and its aspect are each the label most systems gave it among those that predicted the span;
  a tie goes to the label with the higher summed confidence.

    python -m absa_models.ensemble --pred runs/x/s42/predictions.jsonl runs/x/s43/predictions.jsonl \\
        runs/x/s44/predictions.jsonl --out runs/x/ensemble
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .common import ALL_SOURCES, write_results
from .triplets import load_gold, read_predictions, score


def vote(label_conf: list[tuple[str, float]]) -> tuple[str, float]:
    count, conf = defaultdict(int), defaultdict(float)
    for label, c in label_conf:
        count[label] += 1
        conf[label] += c
    best = max(count, key=lambda lab: (count[lab], conf[lab]))
    return best, conf[best] / count[best]


def ensemble(predictions: list[dict[str, list[dict]]], min_votes: int | None = None) -> dict[str, list[dict]]:
    n = len(predictions)
    k = min_votes or n // 2 + 1
    out: dict[str, list[dict]] = {}
    for tid in set().union(*predictions):
        spans: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for pred in predictions:
            for t in pred.get(tid, []):
                spans[(t["start"], t["end"])].append(t)
        kept = []
        for (s, e), ts in sorted(spans.items()):
            if len(ts) < k:
                continue
            sent, sc = vote([(t["sentiment"], t.get("sentiment_confidence", 1.0)) for t in ts])
            asp, ac = vote([(t["aspect"], t.get("aspect_confidence", 1.0)) for t in ts])
            kept.append({"target": ts[0].get("target"), "start": s, "end": e, "sentiment": sent,
                         "sentiment_confidence": round(sc, 4), "aspect": asp, "aspect_confidence": round(ac, 4),
                         "votes": len(ts)})
        out[tid] = kept
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", nargs="+", required=True, help="predictions.jsonl of each system")
    ap.add_argument("--min-votes", type=int, help="default: strict majority")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--sources", nargs="+", default=["finentity", "sentfin", "fiqa"], choices=ALL_SOURCES)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    texts, gold = load_gold(Path(args.processed), args.sources, args.split)
    pred = ensemble([read_predictions(p, texts) for p in args.pred], args.min_votes)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for tid in texts["text_id"]:
            f.write(json.dumps({"text_id": tid, "triplets": pred.get(tid, [])}, ensure_ascii=False) + "\n")
    res = score(texts, gold, pred)
    write_results(args.out, {"config": {k: str(v) for k, v in vars(args).items()}, args.split: res},
                  "Ensemble (span majority vote, label plurality vote)")
    for key in ("all triplet", "finentity triplet", "fiqa triplet"):
        print(f"{key}: {res[key]}")
    print(f"results -> {args.out}")


if __name__ == "__main__":
    main()
