"""Check the data layout and the enhancing-tumour label codes BEFORE running.

  python scripts/inspect_lumiere.py --root /path/to/LUMIERE/Imaging --patients 3

For each mask source it reports, per label value: voxel count, mean CT1
intensity inside the label, and Dice with HD-GLIO label 2. Contrast-enhancing
tumour should be the brightest label on CT1. Edit config.MASK_SOURCES if the
suggested label differs from the configured one.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atr import config as C  # noqa: E402
from atr.io import find_ratings_file, list_patients, load_patient, load_ratings  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--patients", type=int, default=3)
    a = ap.parse_args()

    pids = list_patients(a.root)
    print(f"{len(pids)} patient folders found")
    rf = find_ratings_file(a.root)
    print(f"rating file: {rf}")
    if rf:
        r = load_ratings(rf)
        print(r.rating.value_counts().to_string(), "\n")
        print("unparsed visit names:", r.week.isna().sum())

    stats = {s: {} for s in C.MASK_SOURCES}
    for pid in pids[: a.patients]:
        visits = load_patient(a.root, pid)
        print(f"\n{pid}: {len(visits)} visits")
        for v in visits:
            print(f"  {v.name:12s} CT1={'yes' if v.ct1 else 'NO '} "
                  + " ".join(f"{s}={'yes' if s in v.masks else 'NO'}" for s in C.MASK_SOURCES))
            if not v.ct1 or not v.masks:
                continue
            ct1 = sitk.GetArrayFromImage(sitk.ReadImage(str(v.ct1)))
            ref = None
            if "hd-glio" in v.masks:
                ref = sitk.GetArrayFromImage(sitk.ReadImage(str(v.masks["hd-glio"]))) == 2
            for s, p in v.masks.items():
                seg = sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
                if seg.shape != ct1.shape:
                    print(f"    {s}: shape {seg.shape} != CT1 {ct1.shape} (not in CT1 space?)")
                    continue
                for lab in np.unique(seg[seg > 0]):
                    m = seg == lab
                    d = stats[s].setdefault(int(lab), [0, 0.0, []])
                    d[0] += int(m.sum())
                    d[1] += float(ct1[m].sum())
                    if ref is not None and (m.sum() + ref.sum()):
                        d[2].append(2 * (m & ref).sum() / (m.sum() + ref.sum()))

    print("\nLabel summary (enhancing tumour = brightest on CT1):")
    for s, labs in stats.items():
        if not labs:
            print(f"  {s}: no masks found -> check globs in config.MASK_SOURCES")
            continue
        means = {lab: d[1] / max(d[0], 1) for lab, d in labs.items()}
        for lab, d in sorted(labs.items()):
            dc = f"{np.mean(d[2]):.2f}" if d[2] else "n/a"
            print(f"  {s} label {lab}: voxels {d[0]:>9d}  mean CT1 {means[lab]:8.1f}  "
                  f"Dice vs HD-GLIO label 2: {dc}")
        best = max(means, key=means.get)
        conf = C.MASK_SOURCES[s]["enhancing_labels"]
        flag = "OK" if conf == [best] else "CHECK config.MASK_SOURCES"
        print(f"  -> {s}: brightest label {best}, configured {conf}: {flag}")


if __name__ == "__main__":
    main()
