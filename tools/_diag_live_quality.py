# -*- coding: utf-8 -*-
"""诊断实时摄像头链路的精度损耗：分辨率 / JPEG / 检测尺度 / 裁剪块尺寸。

不写库，只读生产库做推理。
用法：python tools\\_diag_live_quality.py
"""
import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.pipeline import CheckoutPipeline  # noqa: E402
from core.segment import detect_yolo, _YOLO  # noqa: E402
from core.align import upright_crop  # noqa: E402

BASE = os.path.join(ROOT, "app")
DATA = os.path.join(BASE, "data")
MODELS = os.path.join(BASE, "models")
W = os.path.join(MODELS, "yolo_product.pt")


def jpeg_roundtrip(img, q=72):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR) if ok else img


def resize_long(img, long_side):
    h, w = img.shape[:2]
    if max(h, w) <= long_side:
        return img, 1.0
    s = long_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s


def run(img, pipe):
    t0 = time.time()
    res = pipe.recognize(img, annotate=False)
    return res, time.time() - t0


def main():
    pipe = CheckoutPipeline(DATA, models_dir=MODELS, arch="densenet121", detector="yolo",
                            yolo_weights=W, yolo_conf=0.30)
    pipe.threshold, pipe.margin_min = 0.62, 0.03
    print("库：%d SKU / %d 条" % (len(pipe.db.list_sku()), pipe.db.feature_count()))

    imgs = []
    huaxi = r"C:\Users\芦靖琪\Documents\Tencent Files\1079450503\nt_qq\nt_data\Pic\2026-11\Ori\1d9a2240710a0c8d762815adb226c8cc.jpeg"
    if os.path.exists(huaxi):
        imgs.append(("实拍_华西4096", cv2.imdecode(np.fromfile(huaxi, np.uint8), cv2.IMREAD_COLOR)))
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "_unknown", "real_*.png"))):
        imgs.append((os.path.basename(f), cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)))
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "_unknown", "u0*.jpg")))[:4]:
        imgs.append((os.path.basename(f), cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)))

    # 1) 客户端分辨率 × JPEG 对最终判定的影响
    print("\n== 客户端画质（检测 640，特征 384）==")
    print("%-22s %8s %6s %6s %6s %7s %s" % ("图", "长边", "尺寸", "件数", "命中", "耗时s", "结果"))
    for name, img in imgs:
        h0, w0 = img.shape[:2]
        for long_side, q in [(960, 72), (1280, 82), (1600, 88), (9999, 95)]:
            small, s = resize_long(img, long_side)
            if q < 95:
                small = jpeg_roundtrip(small, q)
            res, dt = run(small, pipe)
            it = [i for i in res["items"]]
            desc = " | ".join("%s %.2f/%.3f" % (i.get("name") or "?", i.get("score") or 0,
                                                i.get("margin") or 0) for i in it[:3])
            print("%-22s %8d %4dx%-4d %6d %6d %7.2f %s" % (
                name, long_side, small.shape[1], small.shape[0], len(it),
                sum(1 for i in it if i["status"] == "matched"), dt, desc))

    # 2) 检测尺度对“找到几件/框住多少”的影响
    print("\n== 检测 imgsz 扫描（1600 长边输入）==")
    for name, img in imgs[:4]:
        big, _ = resize_long(img, 1600)
        for imgsz in (640, 960, 1280):
            t0 = time.time()
            dets = detect_yolo(big, weights=W, conf=0.30, imgsz=imgsz)
            dt = time.time() - t0
            areas = [(d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]) for d in dets]
            print("%-20s imgsz=%-5d 框数=%-3d 最大框占比=%.3f 耗时=%.3fs" % (
                name, imgsz, len(dets), max(areas) / float(big.shape[0] * big.shape[1]) if areas else 0, dt))

    # 3) 裁剪块的实际像素尺寸（决定特征质量）
    print("\n== 裁剪块像素（检测框直接裁出来的边长）==")
    for name, img in imgs[:4]:
        small, _ = resize_long(img, 960)
        small = jpeg_roundtrip(small, 72)
        dets = detect_yolo(small, weights=W, conf=0.30, imgsz=640)
        sides = []
        for d in dets:
            p = upright_crop(small, d.box)
            if p is not None:
                sides.append("%dx%d" % (p.shape[1], p.shape[0]))
        print("%-22s 960宽帧 → %s" % (name, ", ".join(sides) or "无框"))


if __name__ == "__main__":
    main()
