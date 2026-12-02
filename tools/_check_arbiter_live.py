"""用真实 FeatureDB.match 复核「近邻并列仲裁」：生产库副本 + 461 条查询 + 目录外 10 张。

不 import 任何实验脚本（避免连带跑别的实验），只读 _exp_q.npz 的 q/y，
目录外样本现场提特征（与线上完全同一条链路：detect_yolo -> upright_crop -> extract_one）。
"""
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop  # noqa: E402
from core.db import FeatureDB  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

z = np.load(os.path.join(ROOT, "dataset", "_exp_q.npz"))
Q, Y = z["q"], list(z["y"])
print("查询 %d 条，漏检 %d" % (len(Y), int(z["miss"])))

tmp = os.path.join(tempfile.gettempdir(), "arb_db_live")
if os.path.isdir(tmp):
    shutil.rmtree(tmp)
os.makedirs(tmp)
dst = os.path.join(tmp, "smartmarket.db")
shutil.copy(os.path.join(ROOT, "app", "data", "smartmarket.db"), dst)
db = FeatureDB(dst)
print("库：%d 条 / %d SKU" % (db.feature_count(), len(set(db._sku_of_row))))

good = bad = rej = 0
via_cnt = {}
for q, y in zip(Q, Y):
    r = db.match(q, threshold=0.62, margin_min=0.03)
    via_cnt[r["via"]] = via_cnt.get(r["via"], 0) + 1
    if r["status"] == "matched":
        if r["sku_id"] == y:
            good += 1
        else:
            bad += 1
            print("  串货 真=%s 判=%s(%s) score=%.4f margin=%.4f via=%s"
                  % (y, r["sku_id"], r["name"], r["score"], r["margin"], r["via"]))
    else:
        rej += 1
        print("  拒识 真=%s score=%.4f margin=%.4f head=%.3f/%.3f"
              % (y, r["score"], r["margin"], r["head_conf"], r["head_margin"]))
n = len(Y)
print("结果：正确 %d / 串货 %d / 拒识 %d = %.2f%%   via=%s"
      % (good, bad, rej, 100.0 * good / n, via_cnt))

ext = FeatureExtractor()
UNK = os.path.join(ROOT, "dataset", "_unknown")
un = seen = 0
for fn in sorted(os.listdir(UNK)):
    if not fn.lower().endswith((".jpg", ".png")) or fn.lower().startswith("real_huaxi"):
        continue
    img = cv2.imdecode(np.fromfile(os.path.join(UNK, fn), np.uint8), cv2.IMREAD_COLOR)
    dets = detect_yolo(img, conf=0.30)
    if not dets:
        continue
    d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    q = ext.extract_one(upright_crop(img, d.box))
    seen += 1
    r = db.match(q, threshold=0.62, margin_min=0.03)
    if r["status"] == "matched":
        un += 1
        print("  目录外放行 %s -> %s %.4f m%.4f via=%s"
              % (fn, r["sku_id"], r["score"], r["margin"], r["via"]))
print("目录外放行 %d / %d" % (un, seen))
