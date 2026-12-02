# -*- coding: utf-8 -*-
"""抓几帧本机摄像头画面，作为“真实桌面”背景/负样本素材。"""
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "dataset", "desk_real")
os.makedirs(OUT, exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
time.sleep(2.0)
n = 0
for i in range(8):
    ok, f = cap.read()
    if not ok or f is None:
        time.sleep(0.4)
        continue
    # 稍微变一下曝光，制造亮度差异
    g = f.astype("float32") * (0.85 + 0.05 * i)
    f = cv2.convertScaleAbs(f, alpha=0.85 + 0.05 * i)
    ok2, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok2:
        buf.tofile(os.path.join(OUT, "desk_%02d.jpg" % i))
    n += 1
cap.release()
print("抓了 %d 帧 -> %s  %s" % (n, OUT, f.shape if n else ""))
