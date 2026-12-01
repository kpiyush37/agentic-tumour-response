"""Run the Stage A agent on clean and failure-injected data, then evaluate.

  python scripts/run.py --root data/synthetic/Imaging --out results/synthetic
  python scripts/run.py --root /path/to/LUMIERE/Imaging --patients 20 --out results/lumiere
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atr import config as C  # noqa: E402
from atr.agent import run_patient  # noqa: E402
from atr.evaluate import confusion, plot_risk_coverage, summarise  # noqa: E402
from atr.inject import FAILURES  # noqa: E402
from atr.io import find_ratings_file, list_patients, load_ratings  # noqa: E402


def run_all(root, pids, ratings, S, plans=None, inject_both=False, seed=0):
    recs = []
    for i, pid in enumerate(tqdm(pids, desc="injected" if plans else "clean")):
        recs += run_patient(root, pid, ratings, S, (plans or {}).get(pid), inject_both, seed + i)
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing Patient-* folders")
    ap.add_argument("--ratings", help="expert rating CSV (found automatically if omitted)")
    ap.add_argument("--patients", type=int, default=0, help="0 = all")
    ap.add_argument("--inject-frac", type=float, default=0.3)
    ap.add_argument("--inject-both", action="store_true",
                    help="inject mask failures into both sources (harder)")
    ap.add_argument("--failures", default=",".join(FAILURES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/run")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ratings = load_ratings(a.ratings or find_ratings_file(a.root))
    pids = [p for p in list_patients(a.root) if p in set(ratings.patient)]
    if a.patients:
        pids = pids[: a.patients]
    S = C.Settings()

    clean = run_all(a.root, pids, ratings, S, seed=a.seed)
    if clean.empty:
        sys.exit("No assessable cases. Run scripts/inspect_lumiere.py to check paths and labels.")

    rng = np.random.default_rng(a.seed)
    kinds = a.failures.split(",")
    pick = rng.random(len(clean)) < a.inject_frac
    plans = {}
    for (pid, visit), p in zip(clean[["patient", "visit"]].itertuples(index=False), pick):
        if p:
            plans.setdefault(pid, {})[visit] = str(rng.choice(kinds))
    injected = run_all(a.root, pids, ratings, S, plans, a.inject_both, seed=a.seed + 1000)

    summary = {"clean": summarise(clean), "injected": summarise(injected),
               "patients": len(pids), "inject_both_sources": a.inject_both}
    for name, df in (("clean", clean), ("injected", injected)):
        df.drop(columns="trace").to_csv(out / f"cases_{name}.csv", index=False)
        with open(out / f"decision_log_{name}.txt", "w") as f:
            for r in df.itertuples():
                f.write(f"=== {r.patient} {r.visit} | expert {r.expert} | injected {r.injected}"
                        f" {r.inject_desc}\n{r.trace}\n  final: {r.decision} {r.pred}\n\n")
        confusion(df).to_csv(out / f"confusion_{name}.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_risk_coverage({"clean": clean, "injected": injected}, out / "risk_coverage.png",
                       f"Risk-coverage, {len(pids)} patients, {len(clean)} follow-ups")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
