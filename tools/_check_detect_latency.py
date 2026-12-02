# -*- coding: utf-8 -*-
"""测 /api/detect 在真实帧尺寸下的端到端耗时（含上传/解码/检测/特征/kNN）。"""
import os
import time

import cv2
import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUAXI = r"C:\Users\芦靖琪\Documents\Tencent Files\1079450503\nt_qq\nt_data\Pic\2026-11\Ori\1d9a2240710a0c8d762815adb226c8cc.jpeg"

img = cv2.imdecode(np.fromfile(HUAXI, np.uint8), cv2.IMREAD_COLOR)
print("原图", img.shape)


def enc(long_side, q):
    h, w = img.shape[:2]
    s = min(1.0, long_side / max(h, w))
    im = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return buf.tobytes(), im.shape, len(buf)


for long_side, q in [(960, 72), (1280, 85), (1600, 88)]:
    data, shape, n = enc(long_side, q)
    ts = []
    for i in range(5):
        t0 = time.time()
        r = requests.post("http://127.0.0.1:8000/api/detect", files={"image": ("frame.jpg", data, "image/jpeg")},
                          timeout=60).json()
        ts.append(time.time() - t0)
    it = r["items"][0] if r.get("items") else {}
    print("%4d q%d %s 上传 %5.0fKB | RTT 中位 %.3fs 最小 %.3fs | 服务端 %ss | %s %.2f" % (
        long_side, q, shape, n / 1024, sorted(ts)[2], min(ts), r.get("elapsed"),
        it.get("name"), it.get("score") or 0))
