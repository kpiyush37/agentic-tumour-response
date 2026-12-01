import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atr.tools import classify_response, dice, match_lesions, measure  # noqa: E402
from atr.evaluate import aurc  # noqa: E402


def img(arr, sp=1.0):
    im = sitk.GetImageFromArray(arr.astype(np.uint8))
    im.SetSpacing([sp] * 3)
    return im


def test_measure_ml():
    a = np.zeros((20, 20, 20)); a[:10, :10, :10] = 1          # 1000 voxels
    assert abs(measure(img(a, 2.0)) - 8.0) < 1e-9              # 1000 * 8 mm3 = 8 ml


def test_dice():
    a = np.zeros((10, 10, 10)); a[:5] = 1
    b = np.zeros((10, 10, 10)); b[:5] = 1
    assert dice(img(a), img(b)) == 1.0
    b[:] = 0; b[5:] = 1
    assert dice(img(a), img(b)) == 0.0


def test_classify():
    assert classify_response(10, 10, 15) == "PD"      # +50 % and +5 ml
    assert classify_response(1.5, 1, 1.3) == "SD"     # +30 % from nadir, not PD
    assert classify_response(10, 1, 2.5) == "PD"      # +150 %, +1.5 ml
    assert classify_response(10, 10, 3) == "PR"       # -70 % from baseline
    assert classify_response(10, 10, 0.05) == "CR"
    assert classify_response(10, 10, 10, new_lesion=True) == "PD"


def test_match_new_lesion():
    a = np.zeros((30, 30, 30)); a[2:8, 2:8, 2:8] = 1
    b = a.copy(); b[20:26, 20:26, 20:26] = 1
    m = match_lesions(img(a), img(b))
    assert len(m["pairs"]) == 1 and len(m["new"]) == 1 and not m["vanished"]


def test_aurc_perfect_ranking():
    conf = np.array([0.9, 0.8, 0.1]); err = np.array([0, 0, 1])
    assert aurc(conf, err) < aurc(-conf, err)
