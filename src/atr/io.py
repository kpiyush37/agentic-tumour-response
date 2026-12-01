"""Reading the LUMIERE folder tree and the expert rating table."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config as C

_WEEK_RE = re.compile(r"week-(\d+)(?:-(\d+))?", re.I)


def parse_week(name: str) -> tuple[int, int]:
    m = _WEEK_RE.search(str(name))
    if not m:
        raise ValueError(f"Cannot parse week from {name!r}")
    return int(m.group(1)), int(m.group(2) or 0)


@dataclass
class Visit:
    patient: str
    name: str            # e.g. "week-044" or "week-000-1"
    week: int
    sub: int
    dir: Path
    ct1: Path | None
    masks: dict[str, Path] = field(default_factory=dict)

    @property
    def key(self) -> tuple[int, int]:
        return (self.week, self.sub)


def _first_match(folder: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(folder.glob(pat))
        if hits:
            return hits[0]
    return None


def list_patients(root: str | Path) -> list[str]:
    return sorted(p.name for p in Path(root).glob(C.PATIENT_GLOB) if p.is_dir())


def load_patient(root: str | Path, pid: str) -> list[Visit]:
    """Tool 1: list time points with image and mask paths, sorted by time."""
    visits = []
    for vdir in Path(root, pid).glob(C.VISIT_GLOB):
        if not vdir.is_dir():
            continue
        week, sub = parse_week(vdir.name)
        ct1 = _first_match(vdir, C.CT1_NAMES)
        masks = {}
        for src, spec in C.MASK_SOURCES.items():
            p = _first_match(vdir, spec["globs"])
            if p is not None:
                masks[src] = p
        visits.append(Visit(pid, vdir.name, week, sub, vdir, ct1, masks))
    return sorted(visits, key=lambda v: v.key)


def _pick(cols, *must, avoid=()):
    for c in cols:
        lc = c.lower()
        if all(m in lc for m in must) and not any(a in lc for a in avoid):
            return c
    return None


def load_ratings(path: str | Path) -> pd.DataFrame:
    """Return a tidy table: patient, visit, week, sub, rating (upper-case)."""
    df = pd.read_csv(path)
    cols = list(df.columns)
    pcol = _pick(cols, "patient") or cols[0]
    dcol = _pick(cols, "date") or _pick(cols, "week") or cols[1]
    rcol = next((c for c in cols if c.strip().lower() == "rating"), None) or _pick(
        cols, "rating", avoid=("rationale", "reason"))
    if rcol is None:
        raise ValueError(f"No rating column found in {cols}")
    out = pd.DataFrame({
        "patient": df[pcol].astype(str).str.strip(),
        "visit": df[dcol].astype(str).str.strip(),
        "rating": df[rcol].astype(str).str.strip().str.upper(),
    })
    wk = out["visit"].map(lambda s: parse_week(s) if _WEEK_RE.search(s) else (None, None))
    out["week"] = [w[0] for w in wk]
    out["sub"] = [w[1] for w in wk]
    return out


def find_ratings_file(root: str | Path) -> Path | None:
    root = Path(root)
    for base in (root, root.parent):
        hits = sorted(base.glob(C.RATING_GLOB))
        if hits:
            return hits[0]
    return None
