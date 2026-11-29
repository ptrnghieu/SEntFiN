import json

import pandas as pd

from absa_data import aspect_votes as av
from absa_data.annotate import ASPECT_TASK


def test_votes_majority_tie_and_shares(tmp_path, monkeypatch):
    monkeypatch.setattr(av, "OUT", tmp_path)
    pd.DataFrame({"uid": ["a", "b", "c"], "source": "sentfin", "split": "test",
                  "aspect": ["Stock/Price Movement", "Market/Sectors", "Other"],
                  "aspect_confidence": ["medium", "medium", "high"], "selection": ["uncertain", "uncertain", "high_check"]
                  }).to_csv(tmp_path / "selection.csv", index=False)
    runs = {"medium": {"a": "Stock/Outlook & Recommendations", "b": "Market/Equity Market", "c": "Other"},
            "high": {"a": "Stock/Outlook & Recommendations", "b": "Economy/Macroeconomy & Trade"}}  # c missing
    for effort, labels in runs.items():
        with av.path_for(effort).open("w") as f:
            for uid, asp in labels.items():
                f.write(json.dumps({"uid": uid, "aspect": asp, "confidence": "high", "model": av.MODEL,
                                    "prompt_version": ASPECT_TASK.version, "reasoning_effort": effort}) + "\n")
    v = av.votes(tmp_path).set_index("uid")
    assert v.at["a", "vote_label"] == "Stock/Outlook & Recommendations" and v.at["a", "vote_top"] == 2
    assert v.at["b", "vote_label"] == "Market/Sectors" and v.at["b", "vote_top"] == 1  # three-way tie: original
    assert v.at["c", "n_votes"] == 2
    assert json.loads(v.at["a", "vote_share"]) == {"Stock/Price Movement": 0.333, "Stock/Outlook & Recommendations": 0.667}
