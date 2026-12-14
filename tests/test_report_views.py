# tests/test_report_views.py
import re
import numpy as np
import pytest
from PIL import Image
from ofs3.report import figures, synthetic
from ofs3.report import __main__ as cli


@pytest.fixture()
def run(tmp_path):
    synthetic.make_run(tmp_path / "run", n_cases=2)
    assert cli.main([str(tmp_path / "run")]) == 0
    return tmp_path / "run"


def test_sheets_and_figures_exist(run):
    for rel in ("S1/sheet.png", "S2/sheet.png", "figures/overview.png", "figures/map.png", "figures/grades.png"):
        im = np.asarray(Image.open(run / rel).convert("RGB"))
        assert im.shape[1] >= 1600 and im.std() > 5, rel                                  # print width, not a blank page


def test_sheet_never_prints_an_unmeasured_height(run):
    text = figures.sheet_text(run / "S2")                                                 # the strings the sheet draws, in order
    assert any("not measured" in s for s in text) and not any(re.search(r"height\s*[:=]?\s*\d", s) for s in text)
    assert any(re.search(r"height\s*[:=]?\s*20\.0 m", s) for s in figures.sheet_text(run / "S1"))


def test_index_links_are_relative_and_exist(run):
    html = (run / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"#]+)"', html)
    assert links and "http" not in html
    for link in links:
        assert not link.startswith(("/", "\\")) and ":" not in link and (run / link).exists(), link
    assert (run / "README.md").is_file()
