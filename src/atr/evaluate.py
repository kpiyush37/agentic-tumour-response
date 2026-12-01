"""Metrics and the risk-coverage figure."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .config import RESPONSE_CLASSES


def risk_coverage(conf: np.ndarray, err: np.ndarray):
    """Sort by confidence (high first); error rate among the top-k answered cases."""
    order = np.argsort(-conf, kind="stable")
    e = err[order].astype(float)
    k = np.arange(1, len(e) + 1)
    return k / len(e), np.cumsum(e) / k


def aurc(conf, err) -> float:
    _, risk = risk_coverage(conf, err)
    return float(risk.mean())


def summarise(df: pd.DataFrame) -> dict:
    err = (df.pred != df.expert).to_numpy()
    err_nv = (df.pred_no_verifier != df.expert).to_numpy()
    ans = df.decision == "answer"
    inj = df.injected != "none"
    out = {
        "n_cases": int(len(df)),
        "acc_no_verifier": float(1 - err_nv.mean()),
        "acc_all_after_retry": float(1 - err.mean()),
        "coverage": float(ans.mean()),
        "acc_answered": float(1 - err[ans.to_numpy()].mean()) if ans.any() else float("nan"),
        "aurc_verifier": aurc(df.confidence.to_numpy(), err),
        "aurc_no_verifier": float(err_nv.mean()),  # no ranking -> flat curve
    }
    if inj.any():
        out["detection_rate"] = float(df.flagged[inj].mean())
        out["abstain_rate_injected"] = float((~ans[inj]).mean())
        out["detection_by_failure"] = df[inj].groupby("injected").flagged.mean().round(2).to_dict()
    if (~inj).any():
        out["false_alarm_rate_clean"] = float(df.flagged[~inj].mean())
        out["abstain_rate_clean"] = float((~ans[~inj]).mean())
    return out


def confusion(df: pd.DataFrame, col="pred") -> pd.DataFrame:
    cm = confusion_matrix(df.expert, df[col], labels=RESPONSE_CLASSES)
    return pd.DataFrame(cm, index=[f"expert {c}" for c in RESPONSE_CLASSES],
                        columns=[f"pred {c}" for c in RESPONSE_CLASSES])


def plot_risk_coverage(runs: dict[str, pd.DataFrame], path, title=""):
    fig, ax = plt.subplots(figsize=(5.2, 4))
    colors = {"clean": "#2a6f97", "injected": "#c8553d"}
    for name, df in runs.items():
        err = (df.pred != df.expert).to_numpy()
        cov, risk = risk_coverage(df.confidence.to_numpy(), err)
        c = colors.get(name, None)
        ax.plot(cov, risk, color=c, lw=2, label=f"{name}: with verifier (AURC {risk.mean():.3f})")
        e_nv = (df.pred_no_verifier != df.expert).mean()
        ax.axhline(e_nv, color=c, ls="--", lw=1.2, label=f"{name}: no verifier ({e_nv:.3f})")
        ans = df.decision == "answer"
        ax.scatter([ans.mean()], [err[ans.to_numpy()].mean() if ans.any() else 0],
                   color=c, zorder=3, s=30)
    ax.set_xlabel("coverage (share of cases answered)")
    ax.set_ylabel("error rate among answered cases")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
