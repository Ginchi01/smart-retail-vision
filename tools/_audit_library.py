# -*- coding: utf-8 -*-
"""体检生产库：每个 SKU 有几条特征、注册图有几张、哪些注册图检测不出商品
（检测不出时 pipeline 会退回整图提特征 = 一条脏样本）。
用法：python tools\\_audit_library.py
"""
import glob
import os
import sqlite3
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.imgio import imread_u  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

DB = os.path.join(ROOT, "app", "data", "smartmarket.db")
REG = os.path.join(ROOT, "dataset", "registration2")
W = os.path.join(ROOT, "app", "models", "yolo_product.pt")

con = sqlite3.connect(DB)
rows = con.execute("SELECT sku_id, COUNT(*), MIN(source), MAX(source) FROM feature GROUP BY sku_id").fetchall()
names = dict(con.execute("SELECT sku_id, name FROM sku").fetchall())
print("%-8s %-24s %-6s %-8s %s" % ("SKU", "名称", "库内条数", "注册图", "检测失败图"))
total_feat = 0
for sid, n, smin, smax in rows:
    total_feat += n
    imgs = sorted(glob.glob(os.path.join(REG, sid, "*.jpg")) + glob.glob(os.path.join(REG, sid, "*.png")))
    bad = []
    for f in imgs:
        im = imread_u(f)
        if im is None:
            bad.append("读不出")
            continue
        d = detect_yolo(im, weights=W, conf=0.30, imgsz=640)
        if not d:
            bad.append(os.path.basename(f))
    print("%-8s %-24s %-8d %-8d %s %s" % (sid, (names.get(sid) or "")[:22], n, len(imgs),
                                          len(bad), ",".join(bad[:6])))
print("合计特征 %d 条 / SKU %d 个" % (total_feat, len(rows)))
src = con.execute("SELECT source, COUNT(*) FROM feature GROUP BY source").fetchall()
print("按来源：", src)
