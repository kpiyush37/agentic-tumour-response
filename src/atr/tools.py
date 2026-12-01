"""Imaging tools. Each returns its result plus the evidence the verifier needs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from . import config as C
from .config import ResponseRule


# --------------------------------------------------------------------------- io
def load_image(path) -> sitk.Image:
    return sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkFloat32)


def get_mask(visit, source: str) -> sitk.Image | None:
    """Tool 2: binary enhancing-tumour mask from one segmentation source."""
    p = visit.masks.get(source)
    if p is None:
        return None
    seg = sitk.ReadImage(str(p))
    arr = sitk.GetArrayFromImage(seg)
    labels = C.MASK_SOURCES[source]["enhancing_labels"]
    out = sitk.GetImageFromArray(np.isin(arr, labels).astype(np.uint8))
    out.CopyInformation(seg)
    return out


def voxel_ml(img: sitk.Image) -> float:
    return float(np.prod(img.GetSpacing())) / 1000.0


# --------------------------------------------------------------- registration
@dataclass
class RegResult:
    transform: sitk.Transform
    ncc: float
    settings: str


def _ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    a, b = a[m], b[m]
    if a.size < 100:
        return 0.0
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    return float((a * b).mean())


def registration_quality(fixed: sitk.Image, moving: sitk.Image, tx: sitk.Transform) -> float:
    res = sitk.Resample(moving, fixed, tx, sitk.sitkLinear, 0.0)
    f = sitk.GetArrayFromImage(fixed)
    r = sitk.GetArrayFromImage(res)
    return _ncc(f, r, (f > 0) & (r > 0))


def register(fixed: sitk.Image, moving: sitk.Image, settings: str = "default") -> RegResult:
    """Tool 3: rigid registration (moving = previous visit, fixed = current).

    settings="default": geometry-centred init, Mattes MI, 2 levels.
    settings="robust":  moments init, more bins/iterations, 3 levels.
    """
    robust = settings == "robust"
    init = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS if robust
        else sitk.CenteredTransformInitializerFilter.GEOMETRY)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=64 if robust else 32)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2 if robust else 0.1, seed=0)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=300 if robust else 150)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1] if robust else [4, 2])
    R.SetSmoothingSigmasPerLevel([2, 1, 0] if robust else [2, 1])
    R.SetInitialTransform(init, inPlace=False)
    tx = R.Execute(fixed, moving)
    return RegResult(tx, registration_quality(fixed, moving, tx), settings)


def resample_mask(mask: sitk.Image, reference: sitk.Image, tx: sitk.Transform) -> sitk.Image:
    return sitk.Resample(mask, reference, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


# ------------------------------------------------------------------ lesions
def components(mask: sitk.Image, min_vox: int = 10):
    arr = sitk.GetArrayFromImage(mask) > 0
    lab, n = ndimage.label(arr)
    if n == 0:
        return lab, []
    sizes = ndimage.sum(arr, lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_vox]
    return lab, keep


def _centroid_mm(lab, i, img):
    idx = np.argwhere(lab == i).mean(axis=0)[::-1]  # z,y,x -> x,y,z
    return np.array(img.TransformContinuousIndexToPhysicalPoint(idx.tolist()))


def match_lesions(prev_in_curr: sitk.Image, curr: sitk.Image, min_vox: int = 10) -> dict:
    """Tool 4: match connected components between two co-registered masks."""
    lp, kp = components(prev_in_curr, min_vox)
    lc, kc = components(curr, min_vox)
    vml = voxel_ml(curr)
    pairs, used_prev = [], set()
    for j in kc:
        cj = lc == j
        overl = {i: int((lp[cj] == i).sum()) for i in kp}
        best = max(overl, key=overl.get) if overl else None
        if best is not None and overl[best] > 0:
            d = float(np.linalg.norm(_centroid_mm(lp, best, curr) - _centroid_mm(lc, j, curr)))
            pairs.append({"prev": best, "curr": j, "centroid_jump_mm": d})
            used_prev.add(best)
    matched_curr = {p["curr"] for p in pairs}
    new = [{"curr": j, "ml": float((lc == j).sum()) * vml} for j in kc if j not in matched_curr]
    vanished = [i for i in kp if i not in used_prev]
    return {"pairs": pairs, "new": new, "vanished": vanished,
            "n_prev": len(kp), "n_curr": len(kc)}


# ------------------------------------------------------------------ measure
def measure(mask: sitk.Image | None) -> float:
    """Tool 5: enhancing-tumour volume in ml."""
    if mask is None:
        return float("nan")
    return float(sitk.GetArrayViewFromImage(mask).sum()) * voxel_ml(mask)


# ----------------------------------------------------------------- classify
def classify_response(baseline_ml: float, nadir_ml: float, current_ml: float,
                      new_lesion: bool = False, rule: ResponseRule | None = None) -> str:
    """Tool 6: simplified volumetric RANO-like rule (not clinical RANO)."""
    r = rule or ResponseRule()
    if new_lesion:
        return "PD"
    if (current_ml >= nadir_ml * (1 + r.pd_increase_from_nadir)
            and current_ml - nadir_ml >= r.pd_min_abs_increase_ml):
        return "PD"
    if current_ml <= r.cr_max_volume_ml:
        return "CR"
    if baseline_ml > 0 and current_ml <= baseline_ml * (1 - r.pr_decrease_from_baseline):
        return "PR"
    return "SD"


def dice(a: sitk.Image | None, b: sitk.Image | None) -> float:
    if a is None or b is None:
        return float("nan")
    x = sitk.GetArrayViewFromImage(a) > 0
    y = sitk.GetArrayViewFromImage(b) > 0
    s = x.sum() + y.sum()
    return float(2 * (x & y).sum() / s) if s else 1.0
