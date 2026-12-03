"""Chance level for the model card's ROC-AUC (added Dec 3): the frozen model type's saved held-out development scores
(GBT + gripper, 5 s, task 07, each robot scored while held out) against 1,000 random shuffles of the outcomes.
No model is trained; only the saved predictions are read. The lockbox is not read.
    python scripts/null_auc.py        writes reports/task07/grip/null_auc.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/task07/grip/null_auc.md"


def main() -> None:
    p = pd.read_csv(ROOT / "reports/task07/grip/armnetbench_M3_gbt_grip.csv")
    cols = {c.lower(): c for c in p.columns}
    p = p[p[cols["t"]] == 5]
    if "balance" in cols:
        p = p[p[cols["balance"]] == "undersample"]
    y, s = p[cols["y"]].to_numpy(), p[cols["score"]].to_numpy()
    real = roc_auc_score(y, s)
    rng = np.random.default_rng(490)
    null = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(1000)])
    lines = ["# Chance level for the real-arm ROC-AUC (development, 5 s)", "",
             f"Saved held-out scores of GBT + gripper (task 07, balance undersample), {len(y)} attempts, "
             f"{int(y.sum())} failures. Outcomes shuffled 1,000 times (seed 490); script `scripts/null_auc.py`.", "",
             f"- Real ROC-AUC: {real:.3f}",
             f"- Shuffled outcomes: mean {null.mean():.3f}, 95th percentile {np.quantile(null, 0.95):.3f}, "
             f"largest {null.max():.3f}", ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
