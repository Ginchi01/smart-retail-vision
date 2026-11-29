import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import imread_u, imwrite_u, paste  # noqa: E402

cat = {c["sku_id"]: c for c in json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))}
sheet = np.full((300, 300 * 6, 3), 200, np.uint8)
for i, sid in enumerate(["SKU008", "SKU016", "SKU011", "SKU003", "SKU015", "SKU020"]):
    c = cat[sid]
    d = os.path.join(ROOT, "dataset", c["dir"])
    img = imread_u(os.path.join(d, sid + ".png"))
    msk = imread_u(os.path.join(d, sid + "_mask.png"), cv2.IMREAD_GRAYSCALE)
    cell = sheet[:, i * 300:(i + 1) * 300]
    paste(cell, img, msk, (150, 150), 0, 200, shadow=True)
    print(sid, img.shape, "mask frac=%.3f" % float((msk > 0).mean()))
imwrite_u(os.path.join(ROOT, "dataset", "_paste_test.png"), sheet)
print("saved")
