"""Deliberate failures, so we know where the errors are."""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

FAILURES = ["drop_lesion", "shift", "swap", "corrupt_registration", "erode"]


def _from_array(arr, ref):
    out = sitk.GetImageFromArray(arr.astype(np.uint8))
    out.CopyInformation(ref)
    return out


def _drop_largest(mask):
    arr = sitk.GetArrayFromImage(mask) > 0
    lab, n = ndimage.label(arr)
    if n:
        sizes = ndimage.sum(arr, lab, range(1, n + 1))
        arr[lab == int(np.argmax(sizes)) + 1] = False
    return _from_array(arr, mask)


def _shift(mask, rng):
    arr = sitk.GetArrayFromImage(mask)
    axis, k = int(rng.integers(0, 3)), int(rng.choice([-1, 1]) * rng.integers(3, 6))
    return _from_array(np.roll(arr, k, axis=axis), mask)


def apply(kind: str, ctx: dict, sources: list[str], rng: np.random.Generator) -> str:
    """Modify the case context in place. Returns a short description."""
    base, prev, curr = ctx["chain"][0], ctx["chain"][-2], ctx["chain"][-1]
    m = ctx["masks"]
    if kind == "drop_lesion":
        for s in sources:
            m[s][base] = _drop_largest(m[s][base])
        return f"largest lesion removed at baseline {base}"
    if kind == "shift":
        for s in sources:
            m[s][curr] = _shift(m[s][curr], rng)
        return f"mask shifted at {curr}"
    if kind == "erode":
        for s in sources:
            m[s][curr] = sitk.BinaryErode(m[s][curr], [3] * 3, sitk.sitkBall, 0, 1)
        return f"mask eroded (r=3) at {curr}"
    if kind == "swap":
        for s in m:
            m[s][prev], m[s][curr] = m[s][curr], m[s][prev]
        ctx["images"][prev], ctx["images"][curr] = ctx["images"][curr], ctx["images"][prev]
        return f"{prev} and {curr} swapped"
    if kind == "corrupt_registration":
        ctx["corrupt_reg_deg"] = float(rng.uniform(15, 30))
        return f"registration rotated by {ctx['corrupt_reg_deg']:.0f} deg"
    raise ValueError(kind)
