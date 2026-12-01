"""Checks after each step, and the continue / retry / abstain decision."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PASS, WARN, FAIL = "pass", "warn", "fail"


@dataclass
class Check:
    name: str
    step: str
    status: str
    reason: str
    value: float | None = None


def source_agreement(dice, vol_a, vol_b, where, thr) -> Check:
    big = max(vol_a, vol_b)
    if big < thr.min_volume_for_dice_ml:
        return Check("source_agreement", "get_mask", PASS, f"{where}: both sources ~empty", dice)
    ratio = big / max(min(vol_a, vol_b), 1e-3)
    if dice < thr.dice_warn or ratio > thr.volume_ratio_warn:
        return Check("source_agreement", "get_mask", WARN,
                     f"{where}: Dice {dice:.2f}, volume ratio {ratio:.1f}", dice)
    return Check("source_agreement", "get_mask", PASS, f"{where}: Dice {dice:.2f}", dice)


def registration(ncc, thr) -> Check:
    st = FAIL if ncc < thr.registration_ncc_fail else PASS
    return Check("registration", "register", st, f"NCC after registration {ncc:.2f}", ncc)


def tracking(match, thr) -> Check:
    jumps = [p["centroid_jump_mm"] for p in match["pairs"]]
    mj = max(jumps, default=0.0)
    if mj > thr.centroid_jump_warn_mm:
        return Check("tracking", "match_lesions", WARN, f"centroid jump {mj:.0f} mm", mj)
    if len(match["new"]) >= thr.max_new_lesions_warn:
        return Check("tracking", "match_lesions", WARN, f"{len(match['new'])} new lesions", mj)
    return Check("tracking", "match_lesions", PASS,
                 f"{len(match['pairs'])} matched, {len(match['new'])} new", mj)


def volume_plausibility(chain, thr) -> Check:
    """chain: list of (visit_name, week, volume_ml) from baseline to current."""
    for (n0, w0, v0), (n1, w1, v1) in zip(chain, chain[1:]):
        hi, lo = max(v0, v1), max(min(v0, v1), 0.1)
        if hi / lo > thr.max_fold_change and hi - min(v0, v1) > thr.max_fold_change_min_abs_ml:
            return Check("volume_plausibility", "measure", FAIL,
                         f"{n0}->{n1}: {v0:.1f} -> {v1:.1f} ml", hi / lo)
        if w1 < w0:
            return Check("volume_plausibility", "measure", FAIL, f"{n1} earlier than {n0}")
    return Check("volume_plausibility", "measure", PASS, "all consecutive changes plausible")


def perturbation_stability(cat, perturbed_cats) -> Check:
    flips = sorted({c for c in perturbed_cats if c != cat})
    if flips:
        return Check("perturbation_stability", "measure", WARN,
                     f"{cat} flips to {'/'.join(flips)} under +/-15 % volume jitter")
    return Check("perturbation_stability", "measure", PASS, "stable under volume jitter")


def label_stability(cat, other_cat) -> Check:
    if other_cat is not None and other_cat != cat:
        return Check("label_stability", "classify_response", WARN,
                     f"{cat} with primary source, {other_cat} with the other source")
    return Check("label_stability", "classify_response", PASS, "same label with both sources")


def decide(checks: list[Check], retries_used: int, max_retries: int, warn_abstain: int) -> str:
    fails = [c for c in checks if c.status == FAIL]
    warns = [c for c in checks if c.status == WARN]
    if fails:
        return "retry" if retries_used < max_retries else "abstain"
    if len(warns) >= warn_abstain:
        return "abstain"
    return "continue"


def confidence(checks: list[Check], retries_used: int) -> float:
    """Simple score for ranking cases (used for the risk-coverage curve)."""
    n_w = sum(c.status == WARN for c in checks)
    n_f = sum(c.status == FAIL for c in checks)
    dices = [c.value for c in checks if c.name == "source_agreement" and c.value is not None
             and not np.isnan(c.value)]
    tie = 0.05 * (min(dices) if dices else 1.0)
    return 1.0 - 0.25 * n_w - 0.5 * n_f - 0.1 * retries_used + tie
