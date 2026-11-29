# -*- coding: utf-8 -*-
"""校准：用注册图自测得分分布 + 未注册网络图看 top1/top2 领先幅度，挑选 threshold / margin。"""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.pipeline import CheckoutPipeline  # noqa: E402

REG = os.path.join(ROOT, "dataset", "registration2")


def imread_u(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def top2(pipe, img):
    r = pipe.recognize(img, annotate=False)
    its = r.get("items", [])
    if not its:
        return None
    it = its[0]
    c = it.get("candidates") or []
    s1 = float(it.get("score", 0))
    s2 = c[1]["score"] if len(c) > 1 else 0.0
    return it.get("sku_id"), s1, s2, len(its)


def main():
    pipe = CheckoutPipeline(os.path.join(ROOT, "app", "data"),
                            models_dir=os.path.join(ROOT, "app", "models"),
                            threshold=0.0, margin_min=0.0, detector="yolo",
                            yolo_weights=os.path.join(ROOT, "app", "models", "yolo_product.pt"))

    ok = bad = 0
    s1s, margins = [], []
    print("== 注册图自测（应命中自身 SKU）==")
    for d in sorted(os.listdir(REG)):
        for f in sorted(glob.glob(os.path.join(REG, d, "*.png"))):
            img = imread_u(f)
            if img is None:
                continue
            t = top2(pipe, img)
            if t is None:
                continue
            sku, s1, s2, nb = t
            s1s.append(s1)
            margins.append(s1 - s2)
            if sku == d:
                ok += 1
            else:
                bad += 1
                if bad <= 8:
                    print("  miss", d, "->", sku, round(s1, 3), "vs", round(s2, 3), "boxes", nb)
    print("自测正确 %d / 错误 %d = %.1f%%" % (ok, bad, 100.0 * ok / max(1, ok + bad)))
    print("top1 分数：min %.3f  p5 %.3f  中位 %.3f" % (
        min(s1s), np.percentile(s1s, 5), np.median(s1s)))
    print("margin：p10 %.3f  中位 %.3f" % (np.percentile(margins, 10), np.median(margins)))

    print("\n== 未注册网络图（看是否认对/领先幅度）==")
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "web_products", "*.jpg"))):
        img = imread_u(f)
        t = top2(pipe, img)
        if t is None:
            print("  %-26s 无框" % os.path.basename(f)[:24])
            continue
        sku, s1, s2, nb = t
        print("  %-26s top1=%-7s %.3f  top2=%.3f  margin=%.3f  boxes=%d"
              % (os.path.basename(f)[:24], sku, s1, s2, s1 - s2, nb))

    print("\n== 手机实拍 4 张 ==")
    for f in ("光明鲜牛奶.jpg", "新希望牛奶.jpg", "相印手帕纸.jpg", "维达抽纸.jpg"):
        img = imread_u(os.path.join(ROOT, "docs", "real_products", f))
        t = top2(pipe, img)
        if t is None:
            print("  %-14s 无框" % f)
            continue
        sku, s1, s2, nb = t
        print("  %-14s top1=%-7s %.3f  top2=%.3f  margin=%.3f  boxes=%d" % (f, sku, s1, s2, s1 - s2, nb))


if __name__ == "__main__":
    main()
