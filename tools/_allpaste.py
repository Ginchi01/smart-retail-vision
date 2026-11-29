import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import imread_u, imwrite_u, paste  # noqa: E402

cat = json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))
cells, cols, ch = [], 5, 330
rows = (len(cat) + cols - 1) // cols
sheet = np.full((rows * ch, cols * ch, 3), 170, np.uint8)
for i, c in enumerate(cat):
    d = os.path.join(ROOT, "dataset", c["dir"])
    img = imread_u(os.path.join(d, c["sku_id"] + ".png"))
    msk = imread_u(os.path.join(d, c["sku_id"] + "_mask.png"), cv2.IMREAD_GRAYSCALE)
    if img.shape[:2] != msk.shape[:2]:
        print("[size mismatch]", c["sku_id"], img.shape, msk.shape)
    cell = sheet[(i // cols) * ch:(i // cols + 1) * ch, (i % cols) * ch:(i % cols + 1) * ch]
    paste(cell, img, msk, (ch // 2, ch // 2 - 10), 0, int(ch * 0.72), shadow=True)
    cv2.putText(cell, c["sku_id"], (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
imwrite_u(os.path.join(ROOT, "dataset", "_all_paste.png"), sheet)
print("saved", sheet.shape)
