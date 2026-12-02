# -*- coding: utf-8 -*-
"""量“商品裁剪块的实际像素边长”对识别的影响：
真实商品照 → 缩到不同边长（模拟离得远、商品在画面里很小）→ 特征 → kNN。
"""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.pipeline import CheckoutPipeline  # noqa: E402
from core.align import upright_crop, letterbox  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

BASE = os.path.join(ROOT, "app")
W = os.path.join(BASE, "models", "yolo_product.pt")
pipe = CheckoutPipeline(os.path.join(BASE, "data"), models_dir=os.path.join(BASE, "models"),
                        arch="densenet121", detector="yolo", yolo_weights=W, yolo_conf=0.30)
pipe.threshold, pipe.margin_min = 0.62, 0.03

files = sorted(glob.glob(os.path.join(ROOT, "dataset", "yolo_v2", "images", "real_val", "*.jpg")))
print("真实照片 %d 张；基线=原图整幅识别结果（当作真值）\n" % len(files))

SIDES = [384, 256, 192, 128, 96, 64]
stat = {L: [0, 0, []] for L in SIDES}

for f in files:
    img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(1.0, 1280.0 / max(h, w))
    big = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
    dets = detect_yolo(big, weights=W, conf=0.30, imgsz=640)
    if not dets:
        print("  %s 无框，跳过" % os.path.basename(f))
        continue
    patch = upright_crop(big, dets[0].box)
    if patch is None:
        continue
    # 基线：34% 内容区（384 图里商品实际占约 92%）
    base = pipe.db.match(pipe.ext.extract([patch])[0], threshold=0.0, margin_min=0.0)
    gt = base.get("sku_id")
    print("%-34s 真值 %s %s" % (os.path.basename(f), gt, base.get("name")))
    for L in SIDES:
        # 把 patch 的内容区缩到 L 见方，再放大回 384，模拟低分辨率
        small = cv2.resize(patch, (max(8, L), max(8, L)), interpolation=cv2.INTER_AREA)
        back = letterbox(small, 384, 0.04)
        m = pipe.db.match(pipe.ext.extract([back])[0], threshold=0.0, margin_min=0.0)
        ok = 1 if m.get("sku_id") == gt else 0
        stat[L][0] += ok
        stat[L][1] += 1
        stat[L][2].append(m.get("score") or 0)

print("\n== 商品裁剪块边长 → 识别正确率 / 平均分 ==")
for L in SIDES:
    ok, n, sc = stat[L]
    print("%3dpx: %2d/%2d = %5.1f%%   平均分 %.3f" % (L, ok, n, 100.0 * ok / max(1, n), np.mean(sc) if sc else 0))
