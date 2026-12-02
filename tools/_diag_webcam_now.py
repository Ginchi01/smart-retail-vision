# -*- coding: utf-8 -*-
"""抓本机摄像头当前画面，跑一遍实时链路，打印每个框的位置/分数/判定，并存标注图。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.pipeline import CheckoutPipeline  # noqa: E402

BASE = os.path.join(ROOT, "app")
pipe = CheckoutPipeline(os.path.join(BASE, "data"), models_dir=os.path.join(BASE, "models"),
                        arch="densenet121", detector="yolo",
                        yolo_weights=os.path.join(BASE, "models", "yolo_product.pt"), yolo_conf=0.30)
pipe.threshold, pipe.margin_min = 0.62, 0.03

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
ok = False
frame = None
for _ in range(12):
    ok, frame = cap.read()
    if ok and frame is not None:
        break
cap.release()
if not ok:
    print("打不开摄像头")
    sys.exit(1)

h, w = frame.shape[:2]
s = min(1.0, 1280.0 / max(h, w))
if s < 1:
    frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
print("画面", frame.shape)

for q in (85,):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    frame = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)

res = pipe.recognize(frame, annotate=True)
print("耗时 %.3fs 框数 %d 命中 %d" % (res["elapsed"], len(res["items"]),
                                  sum(1 for i in res["items"] if i["status"] == "matched")))
H, W = frame.shape[:2]
for i, it in enumerate(res["items"], 1):
    x0, y0, x1, y1 = it["bbox"]
    print("%2d %-14s %-22s 分%.2f margin%.3f 面积%.3f  bbox=(%d,%d,%d,%d)" % (
        i, it["sku_id"] or "-", (it["name"] or "未注册")[:14], it["score"] or 0, it["margin"] or 0,
        (x1 - x0) * (y1 - y0) / float(W * H), x0, y0, x1, y1))

out = os.path.join(ROOT, "dataset", "_diag_shelf", "webcam_now.jpg")
os.makedirs(os.path.dirname(out), exist_ok=True)
cv2.imwrite(out, res["image"])
print("标注图:", out)
