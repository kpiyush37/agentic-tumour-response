"""All tunable settings in one place.

Paths and label codes for LUMIERE are NOT fully documented in the paper.
Run `python scripts/inspect_lumiere.py --root <LUMIERE/Imaging>` once and
adjust MASK_SOURCES below if it reports a mismatch.
"""
from dataclasses import dataclass, field

# --- Data layout -----------------------------------------------------------
PATIENT_GLOB = "Patient-*"
VISIT_GLOB = "week-*"
CT1_NAMES = ["CT1.nii.gz", "CT1_r2s_bet_reg.nii.gz", "CT1.nii"]
RATING_GLOB = "*ExpertRating*.csv"

# Each mask source: glob patterns (relative to the visit folder, tried in
# order) and the integer label(s) that mean contrast-enhancing tumour.
# HD-GLIO-AUTO: 1 = T2/FLAIR abnormality, 2 = contrast-enhancing tumour.
# DeepBraTumIA: label code for enhancing tumour must be VERIFIED with
# scripts/inspect_lumiere.py (it checks which label is brightest on CT1).
MASK_SOURCES = {
    "hd-glio": {
        "globs": [
            "HD-GLIO-AUTO-segmentation/native/*CT1*origspace*.nii.gz",
            "HD-GLIO-AUTO-segmentation/native/*.nii.gz",
        ],
        "enhancing_labels": [2],
    },
    "deepbratumia": {
        "globs": [
            "DeepBraTumIA-segmentation/native/segmentation/*CT1*seg*.nii.gz",
            "DeepBraTumIA-segmentation/native/**/*CT1*.nii.gz",
        ],
        "enhancing_labels": [3],  # VERIFY on real data
    },
}
PRIMARY_SOURCE = "hd-glio"
SECONDARY_SOURCE = "deepbratumia"

# Expert ratings that are not response categories
NON_RESPONSE_RATINGS = {"PRE-OP", "POST-OP", "PREOP", "POSTOP", "NAN", ""}
RESPONSE_CLASSES = ["CR", "PR", "SD", "PD"]


@dataclass
class ResponseRule:
    """Simplified volumetric RANO-like rule (NOT clinical RANO).

    Uses commonly cited volumetric analogues of the bidimensional
    RANO thresholds: +40 % volume ~ +25 % product of diameters,
    -65 % volume ~ -50 % product of diameters.
    """
    pd_increase_from_nadir: float = 0.40
    pd_min_abs_increase_ml: float = 1.0
    pr_decrease_from_baseline: float = 0.65
    cr_max_volume_ml: float = 0.1
    new_lesion_min_ml: float = 1.0


@dataclass
class VerifierThresholds:
    dice_warn: float = 0.5            # source agreement (when both > min volume)
    volume_ratio_warn: float = 2.0    # source volume ratio
    min_volume_for_dice_ml: float = 0.5
    registration_ncc_fail: float = 0.5
    centroid_jump_warn_mm: float = 20.0
    max_new_lesions_warn: int = 3
    max_fold_change: float = 5.0      # between consecutive visits
    max_fold_change_min_abs_ml: float = 5.0
    perturb_rel: float = 0.15         # +/- volume jitter for the stability check


@dataclass
class Settings:
    rule: ResponseRule = field(default_factory=ResponseRule)
    thr: VerifierThresholds = field(default_factory=VerifierThresholds)
    min_component_vox: int = 10
    max_retries: int = 1
    warn_abstain: int = 2
