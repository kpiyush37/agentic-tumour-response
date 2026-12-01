# agentic-tumour-response

A small prototype of an imaging agent that checks its own work. It assesses glioblastoma response across MRI visits, runs a verifier after every step, and abstains (refers to a clinician) when the checks say the result shouldn't be trusted. Every decision is written to a log with its reasons.

The point is not to beat radiologists. The question is narrower: when I break the input on purpose, does the verifier notice, and does abstaining remove errors?

**Status: pipeline built and tested on synthetic data only. No results on real patients yet.** The numbers below come from a synthetic dataset I generated, so they only show that the code runs end to end and the checks react to the failures they were built for.

## Data

Main dataset: **LUMIERE** (Suter et al., 2022). 91 glioblastoma patients, 638 study dates, T1/CT1/T2/FLAIR, automatic segmentations from DeepBraTumIA and HD-GLIO-AUTO, and expert RANO ratings. Available on figshare for non-commercial use. The imaging zip is about 30 GB and isn't included here.

Because both segmentation tools are provided, no GPU or model training is needed. The two tools also give a free disagreement signal.

The paper doesn't list the exact segmentation file names or the integer label codes, so `scripts/inspect_lumiere.py` checks them on your copy before anything runs (see "Running on LUMIERE").

## What it does

Plan for each rated follow-up visit (Stage A, fixed order):

```
load -> get_mask (2 sources) -> register previous->current -> match lesions -> measure -> classify
```

| Step | Tool (`src/atr/tools.py`) | Check (`src/atr/verifier.py`) | Outcome |
|---|---|---|---|
| get_mask | enhancing-tumour mask per source | Dice and volume ratio between HD-GLIO and DeepBraTumIA, at baseline and current visit | warn |
| register | rigid, SimpleITK, Mattes MI | NCC between the visits after registration < 0.5 | fail |
| match_lesions | connected components, overlap matching | centroid jump > 20 mm, or ≥ 3 new lesions | warn |
| measure | enhancing volume (ml) | > 5-fold and > 5 ml change between consecutive visits, or visits out of time order | fail |
| measure | | category flips when current volume is jittered by ±15 % | warn |
| classify | volumetric RANO-like rule | category differs with the other mask source | warn |

Decision policy: any fail → retry once (other mask source for a plausibility fail, more robust registration settings for a registration fail). Still failing → abstain. Two or more warns → abstain. Otherwise answer.

### The response rule is simplified

It is **not** clinical RANO. It uses enhancing volume only, with commonly used volumetric analogues of the bidimensional thresholds:

- PD: new lesion ≥ 1 ml, or volume ≥ nadir × 1.40 and at least 1 ml above nadir
- CR: volume ≤ 0.1 ml
- PR: volume ≤ baseline × 0.35
- SD: everything else

Baseline is the visit rated Post-Op. It ignores non-enhancing disease, steroids, clinical status and confirmation scans, all of which the real criteria use (Wen et al., 2010; RANO 2.0, Wen et al., 2023).

## Failure injection

`src/atr/inject.py` breaks about 30 % of cases in one of five ways: drop the largest lesion at baseline, shift the current mask by 3–5 voxels, swap the previous and current visits, rotate the registration by 15–30°, or erode the current mask (radius 3). By default the mask failures hit only the primary source (HD-GLIO). That's realistic for a single tool glitch, but it also makes them easier to catch because the other tool still disagrees. `--inject-both` breaks both sources, which is the harder test.

## Synthetic results (pipeline test, not a finding)

20 synthetic patients, 100 rated follow-ups, same folder layout as LUMIERE. The synthetic "expert" labels come from the same volume rule plus 8 % random relabelling, so accuracy here is not meaningful.

![risk-coverage](results/synthetic/risk_coverage.png)

| | no verifier | with verifier |
|---|---|---|
| Accuracy, clean | 0.70 (all answered) | 0.85 on the 80 % answered |
| Accuracy, injected run | 0.65 (all answered) | 0.87 on the 71 % answered |
| AURC, clean / injected | 0.30 / 0.35 (flat) | 0.11 / 0.10 |

Injected failures flagged (any warn or fail): 84 % overall. By type: drop lesion, erode and corrupted registration 100 %, shift 75 %, **swap only 40 %**. A swapped visit pair often looks like a plausible trajectory, and none of the current checks looks at time order in the images themselves.

False alarms are high. 48 % of clean cases get at least one warning, though only 20 % lead to abstention. Most of these come from the two synthetic tools disagreeing on small lesions. Whether this holds on real data is the first thing to find out, and I haven't tuned thresholds further on purpose: tuning against data I generated myself would just fit my own noise model.

The full per-case decisions are in `results/synthetic/decision_log_*.txt`. An example where the injected baseline drop is caught:

```
source=hd-glio ... vols(ml)=week-001:0.0, week-013:6.1, week-021:11.8 -> PD
  [warn] source_agreement: week-001: Dice 0.00
  [fail] volume_plausibility: week-001->week-013: 0.0 -> 6.1 ml
  decision: retry
source=deepbratumia ... -> PR
  [warn] label_stability: PR with primary source, PD with the other source
  decision: abstain
```

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests

# synthetic end-to-end test (~2 min on a laptop)
python scripts/make_synthetic.py --out data/synthetic --patients 20
python scripts/run.py --root data/synthetic/Imaging --out results/synthetic
```

### Running on LUMIERE

1. Download the imaging zip and the expert rating CSV from the LUMIERE figshare collection. Put the CSV next to the `Imaging` folder (or pass `--ratings`).
2. Check paths and label codes:
   ```bash
   python scripts/inspect_lumiere.py --root /path/to/LUMIERE/Imaging --patients 3
   ```
   For each source it prints the mean CT1 intensity per label. Contrast-enhancing tumour should be the brightest. If it says `CHECK`, edit `MASK_SOURCES` in `src/atr/config.py`. The DeepBraTumIA code (currently 3) is a guess until this is run.
3. Start with a subset:
   ```bash
   python scripts/run.py --root /path/to/LUMIERE/Imaging --patients 20 --out results/lumiere20
   ```

Outputs: `summary.json`, `cases_*.csv`, `confusion_*.csv`, `decision_log_*.txt`, `risk_coverage.png`.

## Layout

```
src/atr/   config.py  io.py  tools.py  verifier.py  inject.py  agent.py  evaluate.py
scripts/   make_synthetic.py  inspect_lumiere.py  run.py
tests/     test_tools.py
```

## Not done yet

- Real LUMIERE results (the next step)
- Stage B: a Claude model picking which retry to try through tool calls, with the verifier's decision still final
- Calibration plot, and the second datasets (Brain-Tumor-Progression, RIDER Lung CT for test–retest)
- A check that would catch swapped visits

## Limitations

Prototype. Uses the automatic segmentations provided with LUMIERE, not my own. Simplified volume-based response rule. Thresholds are hand-set. No clinical validity is claimed.

## References

- Suter Y, Knecht U, Valenzuela W, et al. The LUMIERE dataset: Longitudinal Glioblastoma MRI with expert RANO evaluation. *Scientific Data* 9, 768 (2022). doi:10.1038/s41597-022-01881-7
- Wen PY, Macdonald DR, Reardon DA, et al. Updated response assessment criteria for high-grade gliomas: Response Assessment in Neuro-Oncology Working Group. *J Clin Oncol* 28(11):1963–1972 (2010).
- Wen PY, van den Bent M, Youssef G, et al. RANO 2.0: Update to the Response Assessment in Neuro-Oncology Criteria for High- and Low-Grade Gliomas in Adults. *J Clin Oncol* 41(33):5187–5199 (2023). doi:10.1200/JCO.23.01059
- Kickingereder P, Isensee F, Tursunova I, et al. Automated quantitative tumour response assessment of MRI in neuro-oncology with artificial neural networks: a multicentre, retrospective study. *Lancet Oncol* 20(5):728–740 (2019).
- Geifman Y, El-Yaniv R. Selective classification for deep neural networks. *NeurIPS* (2017).
- Clark K, Vendt B, Smith K, et al. The Cancer Imaging Archive (TCIA). *J Digit Imaging* 26(6):1045–1057 (2013).
