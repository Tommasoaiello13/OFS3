"""Read one case of an ofs3 run with json and numpy only: python reader_example.py CASE_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

case = Path(sys.argv[1])
f = json.loads((case / "facade.json").read_text(encoding="utf-8"))
print(f["case"], f["status"], "grade", f["grade"]["grade"])
if f["scale"] is not None:
    classes = np.load(case / f["arrays"]["file"])[f["arrays"]["class_map"]]
    m = f["scale"]["m_per_px"]
    print("metres per pixel", m, "scale", f["scale"]["status"])
    for value, count in zip(*np.unique(classes, return_counts=True)):
        print(f["arrays"]["legend"].get(str(int(value)), value), round(float(count) * m * m, 2), "m2")
    print("width m", f["size_m"]["width_m"], "height m", f["size_m"]["height_m"])
    if f["world"] is not None:
        print("wall ends lat lon", f["world"]["left"], f["world"]["right"])
