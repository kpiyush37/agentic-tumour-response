"""Stage A agent: fixed plan, the verifier decides continue / retry / abstain.

Plan per case (one rated follow-up visit):
  load -> get_mask -> register(prev->curr) -> match_lesions -> measure -> classify
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from . import config as C
from . import inject as INJ
from . import tools as T
from . import verifier as V
from .io import load_patient


class PatientData:
    """Lazy, cached access to one patient's images and masks."""

    def __init__(self, root, pid):
        self.pid = pid
        self.visits = load_patient(root, pid)
        self._img, self._mask, self._reg = {}, {}, {}

    def image(self, v):
        if v.name not in self._img:
            self._img[v.name] = T.load_image(v.ct1)
        return self._img[v.name]

    def mask(self, v, src):
        k = (v.name, src)
        if k not in self._mask:
            self._mask[k] = T.get_mask(v, src)
        return self._mask[k]

    def register(self, fixed, moving, settings):
        k = (id(fixed), id(moving), settings)
        if k not in self._reg:
            self._reg[k] = T.register(fixed, moving, settings)
        return self._reg[k]


def _rotation(img, deg):
    rot = sitk.Euler3DTransform()
    c = img.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in img.GetSize()])
    rot.SetCenter(c)
    rot.SetRotation(np.deg2rad(deg), np.deg2rad(deg / 2), 0.0)
    return rot


def run_case(pd_, ctx, source, reg_settings, S: C.Settings):
    """One pass of the fixed plan with a given mask source and registration settings."""
    thr, rule = S.thr, S.rule
    other = C.SECONDARY_SOURCE if source == C.PRIMARY_SOURCE else C.PRIMARY_SOURCE
    chain, base, prev, curr = ctx["chain"], ctx["chain"][0], ctx["chain"][-2], ctx["chain"][-1]
    M = ctx["masks"]
    has_other = all(M[other].get(n) is not None for n in chain)
    checks, log = [], []

    # get_mask -> source agreement
    vols = {n: T.measure(M[source][n]) for n in chain}
    vols_o = {n: T.measure(M[other][n]) for n in chain} if has_other else None
    if has_other:
        for n in (base, curr):
            checks.append(V.source_agreement(T.dice(M[source][n], M[other][n]),
                                             vols[n], vols_o[n], n, thr))

    # register previous -> current
    fixed, moving = ctx["images"][curr], ctx["images"][prev]
    reg = pd_.register(fixed, moving, reg_settings)
    tx = reg.transform
    if ctx.get("corrupt_reg_deg") and reg_settings == "default":
        tx = sitk.CompositeTransform([reg.transform, _rotation(fixed, ctx["corrupt_reg_deg"])])
    ncc = T.registration_quality(fixed, moving, tx)
    checks.append(V.registration(ncc, thr))

    # match lesions
    prev_in_curr = T.resample_mask(M[source][prev], M[source][curr], tx)
    match = T.match_lesions(prev_in_curr, M[source][curr], S.min_component_vox)
    checks.append(V.tracking(match, thr))
    new_lesion = any(n["ml"] >= rule.new_lesion_min_ml for n in match["new"])

    # measure -> plausibility
    week = {n: w for n, w in ctx["weeks"].items()}
    checks.append(V.volume_plausibility([(n, week[n], vols[n]) for n in chain], thr))

    # classify
    def cls(v, current):
        return T.classify_response(v[base], min(v[n] for n in chain[:-1]), current, new_lesion, rule)

    cat = cls(vols, vols[curr])
    pert = [cls(vols, vols[curr] * f) for f in (1 - thr.perturb_rel, 1 + thr.perturb_rel)]
    checks.append(V.perturbation_stability(cat, pert))
    checks.append(V.label_stability(cat, cls(vols_o, vols_o[curr]) if has_other else None))

    log.append(f"source={source} reg={reg_settings} vols(ml)="
               + ", ".join(f"{n}:{vols[n]:.1f}" for n in chain)
               + f" new_lesion={new_lesion} -> {cat}")
    return cat, checks, log


def assess_case(pd_, k, b, ratings, S, inject_kind=None, inject_both=False, rng=None):
    vs = pd_.visits
    chain_v = [v for v in vs[b:k + 1]
               if v.ct1 is not None and pd_.mask(v, C.PRIMARY_SOURCE) is not None]
    ctx = {
        "chain": [v.name for v in chain_v],
        "weeks": {v.name: v.week + v.sub / 10 for v in chain_v},
        "masks": {s: {v.name: pd_.mask(v, s) for v in chain_v} for s in C.MASK_SOURCES},
        "images": {v.name: pd_.image(v) for v in chain_v[-2:]},
    }
    rec = {"patient": pd_.pid, "visit": vs[k].name, "expert": ratings,
           "injected": inject_kind or "none", "inject_desc": ""}
    if inject_kind:
        srcs = list(C.MASK_SOURCES) if inject_both else [C.PRIMARY_SOURCE]
        rec["inject_desc"] = INJ.apply(inject_kind, ctx, srcs, rng)

    source, reg_settings, retries, trace = C.PRIMARY_SOURCE, "default", 0, []
    while True:
        cat, checks, log = run_case(pd_, ctx, source, reg_settings, S)
        if retries == 0:
            rec["pred_no_verifier"] = cat
        decision = V.decide(checks, retries, S.max_retries, S.warn_abstain)
        trace += log + [f"  [{c.status}] {c.name}: {c.reason}" for c in checks]
        trace.append(f"  decision: {decision}")
        if decision != "retry":
            break
        failed = {c.name for c in checks if c.status == V.FAIL}
        if "registration" in failed:
            reg_settings = "robust"
        if failed - {"registration"}:
            source = C.SECONDARY_SOURCE if source == C.PRIMARY_SOURCE else C.PRIMARY_SOURCE
        retries += 1

    rec.update({
        "pred": cat,
        "decision": "abstain" if decision == "abstain" else "answer",
        "confidence": V.confidence(checks, retries),
        "retries": retries,
        "n_warn": sum(c.status == V.WARN for c in checks),
        "n_fail": sum(c.status == V.FAIL for c in checks),
        "flagged": retries > 0 or any(c.status != V.PASS for c in checks),
        "final_source": source,
        "trace": "\n".join(trace),
    })
    return rec


def baseline_index(visits, rating_of) -> int | None:
    post = [i for i, v in enumerate(visits) if rating_of.get(v.key) in ("POST-OP", "POSTOP")]
    if post:
        return post[-1]
    later = [i for i, v in enumerate(visits) if v.week > 0]
    return later[0] if later else None


def run_patient(root, pid, ratings_df, S: C.Settings, plan: dict | None = None,
                inject_both=False, seed=0):
    """Assess every rated follow-up of one patient. plan: {visit_name: failure kind}."""
    pd_ = PatientData(root, pid)
    r = ratings_df[ratings_df.patient == pid]
    rating_of = {(int(w), int(s)): x for w, s, x in zip(r.week, r["sub"], r.rating)
                 if w == w}
    b = baseline_index(pd_.visits, rating_of)
    if b is None:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for k in range(b + 1, len(pd_.visits)):
        v = pd_.visits[k]
        exp = rating_of.get(v.key)
        if exp not in C.RESPONSE_CLASSES or v.ct1 is None or pd_.mask(v, C.PRIMARY_SOURCE) is None:
            continue
        kind = (plan or {}).get(v.name)
        out.append(assess_case(pd_, k, b, exp, S, kind, inject_both, rng))
    return out
