import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import imread_u, imwrite_u, paste  # noqa: E402

test = imread_u(os.path.join(ROOT, "dataset", "_paste_test.png"))
white = ((test >= 245).all(axis=2)).astype(np.uint8)
for i in range(6):
    cell = white[:, i * 300:(i + 1) * 300]
    ys, xs = np.where(cell > 0)
    print(i, "white px=%d bbox=%s" % (len(xs), (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None))

# 直接检查单张：把 SKU016 贴到纯色背景，统计白像素是否超出掩膜
import json
cat = {c["sku_id"]: c for c in json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))}
c = cat["SKU016"]
d = os.path.join(ROOT, "dataset", c["dir"])
img = imread_u(os.path.join(d, "SKU016.png"))
msk = imread_u(os.path.join(d, "SKU016_mask.png"), cv2.IMREAD_GRAYSCALE)
print("crop", img.shape, "mask bbox touches border?",
      bool(msk[0].any()), bool(msk[-1].any()), bool(msk[:, 0].any()), bool(msk[:, -1].any()))
bg = np.full((700, 400, 3), 150, np.uint8)
paste(bg, img, msk, (200, 350), 0, 500, shadow=False)
white2 = ((bg >= 245).all(axis=2)).astype(np.uint8)
ys, xs = np.where(white2 > 0)
print("pasted white px=%d bbox=%s" % (len(xs), (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None))
imwrite_u(os.path.join(ROOT, "dataset", "_paste_one.png"), bg)
