"""由商品抠图批量生成注册图（每 SKU 8 视角：正/背/侧/俯/倒置/不同尺度）。

真实部署时换成手机多角度实拍即可；这里用于在没有实物相机的情况下建库。
用法：python tools/build_registration.py --out dataset/registration2
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import add_noise, imread_u, imwrite_u, jpeg_roundtrip, paste  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "dataset", "registration2"))
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    cat = json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))
    os.makedirs(args.out, exist_ok=True)

    for c in cat:
        d = os.path.join(ROOT, "dataset", c["dir"])
        crop = imread_u(os.path.join(d, c["sku_id"] + ".png"))
        cmask = imread_u(os.path.join(d, c["sku_id"] + "_mask.png"), cv2.IMREAD_GRAYSCALE)
        outdir = os.path.join(args.out, c["sku_id"])
        os.makedirs(outdir, exist_ok=True)
        for i in range(args.views):
            bg_tone = rng.choice([255, 252, 246, 238])
            canvas = np.full((720, 720, 3), bg_tone, np.uint8)
            angle = rng.uniform(-28, 28)
            if i % 4 == 1:
                angle += 180                      # 倒置视角，抗翻转
            th = rng.randint(300, 470)
            cx = 360 + rng.randint(-40, 40)
            cy = 360 + rng.randint(-30, 30)
            paste(canvas, crop, cmask, (cx, cy), angle, th, shadow=(i % 2 == 0))
            canvas = add_noise(canvas, sigma=rng.uniform(1.2, 2.6), gamma=rng.uniform(0.94, 1.06))
            canvas = jpeg_roundtrip(canvas, rng.choice([83, 88, 92]))
            imwrite_u(os.path.join(outdir, "%02d.png" % i), canvas)
        print("[register] %s × %d" % (c["sku_id"], args.views))
    print("注册图目录 -> %s" % args.out)


if __name__ == "__main__":
    main()
