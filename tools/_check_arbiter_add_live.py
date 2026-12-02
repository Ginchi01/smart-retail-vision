"""真实链路「用户自己加样本」仿真：走 FeatureDB.add_feature 的真实门控 + 头部重训。

每个 SKU 抽 30% 的查询特征当真样本入库（与端侧「采样本」同一函数），
再用剩下的 70% 查询 + 目录外图片复测，看精度是否稳住、门控是否挡住重复角度。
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

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261202

z = np.load(os.path.join(ROOT, "dataset", "_exp_q.npz"))
Q, Y = z["q"], list(z["y"])

rng = np.random.default_rng(SEED)
up_idx, te_idx = [], []
for s in sorted(set(Y)):
    pos = np.where(np.array(Y) == s)[0]
    rng.shuffle(pos)
    k = max(2, int(round(len(pos) * 0.30)))
    up_idx.extend(pos[:k])
    te_idx.extend(pos[k:])

tmp = os.path.join(tempfile.gettempdir(), "arb_add_live_%d" % SEED)
if os.path.isdir(tmp):
    shutil.rmtree(tmp)
os.makedirs(tmp)
dst = os.path.join(tmp, "smartmarket.db")
shutil.copy(os.path.join(ROOT, "app", "data", "smartmarket.db"), dst)
db = FeatureDB(dst)
base = db.feature_count()

stat = {}
for i in up_idx:
    r = db.add_feature(Y[i], Q[i])
    stat[r["status"]] = stat.get(r["status"], 0) + 1
print("seed=%d  上传 %d 条（原库 %d）-> 入库结果 %s，现库 %d 条"
      % (SEED, len(up_idx), base, stat, db.feature_count()))

good = bad = rej = 0
via_cnt = {}
for i in te_idx:
    r = db.match(Q[i], threshold=0.62, margin_min=0.03)
    via_cnt[r["via"]] = via_cnt.get(r["via"], 0) + 1
    if r["status"] == "matched":
        if r["sku_id"] == Y[i]:
            good += 1
        else:
            bad += 1
            print("  串货 真=%s 判=%s score=%.4f margin=%.4f via=%s"
                  % (Y[i], r["sku_id"], r["score"], r["margin"], r["via"]))
    else:
        rej += 1
print("剩余 %d 条：正确 %d / 串货 %d / 拒识 %d = %.2f%%  via=%s"
      % (len(te_idx), good, bad, rej, 100.0 * good / len(te_idx), via_cnt))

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
