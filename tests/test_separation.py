"""Offline tests of the central building separator (``separation``): no weights, no network, no image pixels.

The decision pieces (decode at the score threshold, the silence rule, the central instance) are checked on synthetic
arrays. The loader is checked for what it must refuse: a checkpoint that is not the tested file, and a base
configuration artefact that is not the shipped one. The GPU parity with an earlier implementation on the design frames is a
separate script (see the thesis), not a unit test: it needs the weights and the images.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ofs3 import separation as S
from ofs3.separation import model as M


def test_constants_are_the_graded_configuration():
    assert (S.KEEP_THRESHOLD, S.DECODE_THRESHOLD, S.BAND, S.SILENCE_SHARE) == (0.05, 0.95, (304, 336), 0.5)
    assert S.CHECKPOINT_SHA256 == "ad00b921f779df26740bb698c821f04149b0d19acd25df51a06ee3128e5ee08c"
    assert S.CHECKPOINT_MD5 == "2e44ea729b588fc608cb041b1cc3ccf9"   # legacy tag of the frame cache, not an integrity check


def test_label_map_paints_the_best_score_last_and_drops_below_threshold():
    sc = np.array([0.5, 0.99, 0.97], np.float32)
    mk = np.zeros((3, 4, 4), bool)
    mk[0, 0] = True
    mk[1, :2] = True
    mk[2, 1:3] = True
    lab, k = S.label_map(sc, mk, (4, 4))
    assert k == 2
    assert lab[0, 0] == 1 and lab[1, 0] == 1 and lab[2, 0] == 2 and lab[3, 0] == 0


def test_label_map_threshold_is_inclusive_and_empty_gives_zero():
    lab, k = S.label_map(np.array([0.95], np.float32), np.ones((1, 2, 2), bool), (2, 2))
    assert k == 1 and lab.min() == 1
    lab, k = S.label_map(np.array([0.9499], np.float32), np.ones((1, 2, 2), bool), (2, 2))
    assert k == 0 and not lab.any()


def test_silent_rule():
    on = np.zeros((10, 640), bool)
    lab = np.zeros((10, 640), np.int32)
    assert S.silent(lab, on), "an empty band is silent"
    on[:, 300:340] = True
    assert S.silent(lab, on), "an uncovered band is silent"
    lab[:, 300:340] = 1
    assert not S.silent(lab, on), "a covered band is not silent"
    lab[:, 304:320] = 0
    assert not S.silent(lab, on), "exactly half covered is not silent (the share must be BELOW one half)"
    lab[:, 320] = 0
    assert S.silent(lab, on)


def test_central_instance_owns_most_band_pixels_ties_to_the_better_score():
    lab = np.zeros((10, 640), np.int32)
    lab[:, 300:320] = 1
    lab[:, 320:340] = 2
    on = np.zeros((10, 640), bool)
    on[:, 300:340] = True
    assert S.central_instance(lab, 2, on) == 1
    on[:, 304:310] = False
    assert S.central_instance(lab, 2, on) == 2
    assert S.central_instance(lab, 2, np.zeros_like(on)) == 0
    assert S.central_instance(lab, 0, on) == 0


def test_decide_returns_the_whole_mask_when_silent_else_the_instance():
    lab = np.zeros((10, 640), np.int32)
    lab[:, 300:320] = 1
    lab[:, 320:340] = 2
    on = np.zeros((10, 640), bool)
    on[:, 300:340] = True
    on[:, 304:310] = False
    d = S.decide(np.array([0.99, 0.98], np.float32), np.stack([lab == 1, lab == 2]), on)
    assert not d.silent and d.arm == "instance cut" and d.central_label == 2
    assert np.array_equal(d.central, lab == 2)
    d = S.decide(np.zeros(0, np.float32), np.zeros((0, 10, 640), bool), on)
    assert d.silent and d.arm == "no cut" and d.k == 0 and d.central_label == 0
    assert np.array_equal(d.central, on)


def test_a_changed_checkpoint_is_refused(tmp_path):
    bad = tmp_path / "best.pt"
    bad.write_bytes(b"not the tested checkpoint")
    with pytest.raises(ValueError, match="not the tested checkpoint"):
        M.check_checkpoint(str(bad))


def test_a_missing_checkpoint_path_is_refused(monkeypatch):
    monkeypatch.delenv(M.CHECKPOINT_ENV, raising=False)
    with pytest.raises(ValueError, match=M.CHECKPOINT_ENV):
        M.checkpoint_path(None)


def test_the_checkpoint_path_comes_from_the_argument_else_the_environment(monkeypatch):
    monkeypatch.setenv(M.CHECKPOINT_ENV, "from_env.pt")
    assert M.checkpoint_path(None) == "from_env.pt"
    assert M.checkpoint_path("given.pt") == "given.pt"


def test_base_config_artefacts_are_the_shipped_files(tmp_path):
    for name, sha in M.BASE_FILES.items():
        assert M._sha256(str(M.ARTEFACTS / name)) == sha
    bad = tmp_path / "config.json"
    shutil.copyfile(M.ARTEFACTS / "config.json", bad)
    with open(bad, "ab") as fh:
        fh.write(b" ")
    with pytest.raises(ValueError, match="not the shipped artefact"):
        M.check_artefact(str(bad), M.BASE_FILES["config.json"])


def test_normalisation_comes_from_the_shipped_preprocessor_config():
    mean, std = M.normalisation()
    assert np.allclose(mean, [0.485, 0.456, 0.406], atol=1e-6) and np.allclose(std, [0.229, 0.224, 0.225], atol=1e-6)


def test_import_loads_no_heavy_runtime():
    root = Path(__file__).resolve().parent.parent.parent
    code = ("import sys; import ofs3.separation; "
            "print(sorted(m for m in ('torch', 'transformers', 'cv2') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
