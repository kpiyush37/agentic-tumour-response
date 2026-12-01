"""Generate a small SYNTHETIC dataset with the same folder layout as LUMIERE.

Purpose: test the pipeline end to end without the 30 GB download.
Results on this data say nothing about real tumours.

  python scripts/make_synthetic.py --out data/synthetic --patients 20
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atr.tools import classify_response  # noqa: E402

SHAPE = (64, 96, 96)    # z, y, x
SPACING = 1.5           # mm, isotropic
VOX_ML = SPACING ** 3 / 1000


def grid_mm():
    z, y, x = np.indices(SHAPE).astype(np.float32)
    c = (np.array(SHAPE) - 1) / 2
    return (z - c[0]) * SPACING, (y - c[1]) * SPACING, (x - c[2]) * SPACING


Z, Y, X = grid_mm()
BRAIN = (Z / 42) ** 2 + (Y / 62) ** 2 + (X / 55) ** 2 <= 1


def anatomy(rng):
    tex = ndimage.gaussian_filter(rng.normal(size=SHAPE), 3)
    tex = (tex - tex.mean()) / tex.std()
    img = (100 + 25 * tex) * BRAIN
    vent = ((Z / 12) ** 2 + (Y / 25) ** 2 + ((np.abs(X) - 10) / 6) ** 2) <= 1
    img[vent] = 30
    return img.astype(np.float32)


def ball(center, vol_ml):
    if vol_ml <= 0:
        return np.zeros(SHAPE, bool)
    r = (3 * vol_ml / (4 * np.pi)) ** (1 / 3) * 10  # mm
    return ((Z - center[0]) ** 2 + (Y - center[1]) ** 2 + (X - center[2]) ** 2) <= r ** 2


def to_img(arr, dtype):
    im = sitk.GetImageFromArray(arr.astype(dtype))
    im.SetSpacing([SPACING] * 3)
    im.SetOrigin([-(s - 1) / 2 * SPACING for s in SHAPE[::-1]])
    return im


def move(arr, tx, interp, dtype):
    im = to_img(arr, dtype)
    return sitk.GetArrayFromImage(sitk.Resample(im, im, tx, interp, 0))


def tool_mask(true, rng, glitch_p):
    m = true.copy()
    r = rng.random()
    if r < 0.4:
        m = ndimage.binary_dilation(m)
    elif r < 0.8:
        m = ndimage.binary_erosion(m)
    if rng.random() < glitch_p:  # occasional natural tool failure
        m = np.zeros_like(m) if rng.random() < 0.5 else ndimage.binary_dilation(m, iterations=4)
    return m


def make_patient(pid, out, rng, rows):
    img0 = anatomy(rng)
    c1 = np.array([rng.uniform(-15, 15), rng.uniform(-30, 30), rng.choice([-1, 1]) * rng.uniform(15, 30)])
    c2 = c1 * np.array([1, -1, -1])  # possible new lesion elsewhere
    kind = rng.choice(["responder", "stable", "progressor", "late"])
    n_fu = int(rng.integers(3, 8))
    weeks = [0, int(rng.integers(1, 4))]
    for _ in range(n_fu):
        weeks.append(weeks[-1] + int(rng.integers(8, 13)))
    v = rng.uniform(1.5, 12)
    vols, new = [rng.uniform(20, 40), v], [0.0, 0.0]
    for i in range(n_fu):
        trend = {"responder": -0.45, "stable": 0.0, "progressor": 0.35,
                 "late": 0.0 if i < n_fu // 2 else 0.5}[kind]
        v = max(v * np.exp(trend + rng.normal(0, 0.15)), 0.0)
        if kind == "responder" and v < 0.15:
            v = 0.0
        vols.append(v)
        nv = new[-1] * 1.5 if new[-1] else (2.0 if kind != "responder" and rng.random() < 0.08 else 0.0)
        new.append(nv)

    for i, (w, vol, nv) in enumerate(zip(weeks, vols, new)):
        name = f"week-{w:03d}"
        vdir = out / pid / name
        (vdir / "HD-GLIO-AUTO-segmentation/native").mkdir(parents=True, exist_ok=True)
        (vdir / "DeepBraTumIA-segmentation/native/segmentation").mkdir(parents=True, exist_ok=True)
        enh = ball(c1, vol) | ball(c2, nv)
        tx = sitk.Euler3DTransform()
        tx.SetRotation(*np.deg2rad(rng.uniform(-4, 4, 3)))
        tx.SetTranslation(rng.uniform(-4, 4, 3).tolist())
        img = img0.copy()
        img[enh] = 210
        img = img + rng.normal(0, 4, SHAPE) * BRAIN
        img_m = move(img, tx, sitk.sitkLinear, np.float32)
        enh_m = move(enh, tx, sitk.sitkNearestNeighbor, np.uint8) > 0
        edema = ndimage.binary_dilation(enh_m, iterations=3) & ~enh_m
        sitk.WriteImage(to_img(img_m, np.float32), str(vdir / "CT1.nii.gz"))
        hd = tool_mask(enh_m, rng, 0.03)
        hd_lab = np.where(hd, 2, np.where(edema, 1, 0))
        sitk.WriteImage(to_img(hd_lab, np.uint8),
                        str(vdir / "HD-GLIO-AUTO-segmentation/native/segmentation_CT1_origspace.nii.gz"))
        db = tool_mask(enh_m, rng, 0.03)
        db_lab = np.where(db, 3, np.where(edema, 2, 0))
        sitk.WriteImage(to_img(db_lab, np.uint8),
                        str(vdir / "DeepBraTumIA-segmentation/native/segmentation/CT1_seg_mask.nii.gz"))

        if i == 0:
            rating = "Pre-Op"
        elif i == 1:
            rating = "Post-Op"
        else:
            tot = [a + b for a, b in zip(vols, new)]
            rating = classify_response(tot[1], min(tot[1:i]), tot[i], nv > 0 and new[i - 1] == 0)
            if rng.random() < 0.08:  # expert disagreement with the simple rule
                rating = rng.choice(["CR", "PR", "SD", "PD"])
        rows.append({"Patient": pid, "Date": name, "Rating": rating,
                     "Rating rationale (synthetic)": kind})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--patients", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out) / "Imaging"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    for i in range(1, a.patients + 1):
        make_patient(f"Patient-{i:03d}", out, rng, rows)
    pd.DataFrame(rows).to_csv(Path(a.out) / "LUMIERE-ExpertRating-SYNTHETIC.csv", index=False)
    print(f"wrote {a.patients} synthetic patients to {out}")


if __name__ == "__main__":
    main()
