"""诊断：加样本后库变密，未知件最高分被抬高（u07 旺仔 0.6370/m0.0695 误放行）。

收集三种场景下每条查询的 (score, margin, via, 对错) 与目录外 (score, margin, via)，
再在离线数据上评估「低 margin 必须高 score」这类收紧规则，要求：
  真样本不丢（基库 460、加样本 323 全保），未知件 0 放行。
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


def fresh_db(tag):
    d = os.path.join(tempfile.gettempdir(), "guard_" + tag)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    dst = os.path.join(d, "smartmarket.db")
    shutil.copy(os.path.join(ROOT, "app", "data", "smartmarket.db"), dst)
    return FeatureDB(dst)


def run(db, qs, labels=None, tag=""):
    rows = []
    for i, q in enumerate(qs):
        r = db.match(q, threshold=0.62, margin_min=0.03)
        ok = (r["status"] == "matched")
        if ok and labels is not None:
            ok = (r["sku_id"] == labels[i])
        rows.append(dict(scen=tag, kind="real", score=r["score"], margin=r["margin"],
                         via=r["via"], hc=r["head_conf"], hm=r["head_margin"],
                         matched=r["status"] == "matched", correct=ok, sku=r["sku_id"]))
    return rows


# 目录外特征（只提一次）
ext = FeatureExtractor()
UNK = os.path.join(ROOT, "dataset", "_unknown")
uq, uf = [], []
for fn in sorted(os.listdir(UNK)):
    if not fn.lower().endswith((".jpg", ".png")) or fn.lower().startswith("real_huaxi"):
        continue
    img = cv2.imdecode(np.fromfile(os.path.join(UNK, fn), np.uint8), cv2.IMREAD_COLOR)
    dets = detect_yolo(img, conf=0.30)
    if not dets:
        continue
    d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    uq.append(ext.extract_one(upright_crop(img, d.box)))
    uf.append(fn)
print("目录外图片 %d 张" % len(uq))

rows = []

# A. 基库
db = fresh_db("base")
rows += run(db, Q, Y, "base")
for q, fn in zip(uq, uf):
    r = db.match(q, threshold=0.62, margin_min=0.03)
    rows.append(dict(scen="base", kind="unk", score=r["score"], margin=r["margin"], via=r["via"],
                     hc=r["head_conf"], hm=r["head_margin"],
                     matched=r["status"] == "matched", correct=False, sku=[fn, r["sku_id"]]))
print("base 库 %d 条" % db.feature_count())

# B. 加样本（若干种子）
for seed in (20261202, 3, 11, 29):
    rng = np.random.default_rng(seed)
    up, te = [], []
    for s in sorted(set(Y)):
        pos = np.where(np.array(Y) == s)[0]
        rng.shuffle(pos)
        k = max(2, int(round(len(pos) * 0.30)))
        up.extend(pos[:k])
        te.extend(pos[k:])
    db = fresh_db("add%d" % seed)
    for i in up:
        db.add_feature(Y[i], Q[i])
    tag = "add%d" % seed
    rows += run(db, [Q[i] for i in te], [Y[i] for i in te], tag)
    for q, fn in zip(uq, uf):
        r = db.match(q, threshold=0.62, margin_min=0.03)
        rows.append(dict(scen=tag, kind="unk", score=r["score"], margin=r["margin"], via=r["via"],
                         hc=r["head_conf"], hm=r["head_margin"],
                         matched=r["status"] == "matched", correct=False, sku=[fn, r["sku_id"]]))
    print("%s 库 %d 条，测试 %d 条" % (tag, db.feature_count(), len(te)))

# ---- 现状 ----
print("\n==== 现状（threshold 0.62 / margin 0.03 + 头 + 仲裁）====")
for scen in sorted(set(r["scen"] for r in rows)):
    rs = [r for r in rows if r["scen"] == scen]
    real = [r for r in rs if r["kind"] == "real"]
    unk = [r for r in rs if r["kind"] == "unk"]
    good = sum(1 for r in real if r["correct"])
    wrong = sum(1 for r in real if r["matched"] and not r["correct"])
    rej = sum(1 for r in real if not r["matched"])
    ua = sum(1 for r in unk if r["matched"])
    print("%-8s 真件 %3d 正确 %3d 串货 %d 拒识 %2d = %6.2f%% | 目录外放行 %d" %
          (scen, len(real), good, wrong, rej, 100.0 * good / len(real), ua))

# ---- 风险行 ----
print("\n==== 会让规则有冲突的行 ====")
for r in rows:
    if r["kind"] == "unk" and r["matched"]:
        print("  未知放行 %-8s score=%.4f m=%.4f via=%-7s %s" % (r["scen"], r["score"], r["margin"], r["via"], r["sku"]))
risk = [r for r in rows if r["kind"] == "real" and r["correct"] and r["margin"] < 0.10 and r["score"] < 0.72]
print("  真样本里 margin<0.10 且 score<0.72 的：%d 条" % len(risk))
for r in risk:
    print("    %-8s score=%.4f m=%.4f via=%-7s sku=%s" % (r["scen"], r["score"], r["margin"], r["via"], r["sku"]))

# ---- 候选规则 ----
RULES = [
    ("R1 knn: m<0.08 & s<0.70 拒", lambda r: not (r["via"] == "knn" and r["margin"] < 0.08 and r["score"] < 0.70)),
    ("R2 knn: m<0.10 & s<0.70 拒", lambda r: not (r["via"] == "knn" and r["margin"] < 0.10 and r["score"] < 0.70)),
    ("R3 全部: m<0.08 & s<0.70 拒", lambda r: not (r["margin"] < 0.08 and r["score"] < 0.70)),
    ("R4 knn: m<0.08 & s<0.72 拒", lambda r: not (r["via"] == "knn" and r["margin"] < 0.08 and r["score"] < 0.72)),
    ("R5 knn: m<0.09 & s<0.71 拒", lambda r: not (r["via"] == "knn" and r["margin"] < 0.09 and r["score"] < 0.71)),
    ("R6 (m<0.08&s<0.70) 或 (m<0.05&s<0.75) 拒", lambda r: not ((r["margin"] < 0.08 and r["score"] < 0.70) or (r["margin"] < 0.05 and r["score"] < 0.75))),
]
print("\n==== 候选收紧规则 ====")
for name, fn in RULES:
    print("- %s" % name)
    for scen in sorted(set(r["scen"] for r in rows)):
        rs = [r for r in rows if r["scen"] == scen]
        real = [r for r in rs if r["kind"] == "real"]
        unk = [r for r in rs if r["kind"] == "unk"]
        good = sum(1 for r in real if r["correct"] and fn(r))
        wrong = sum(1 for r in real if r["matched"] and not r["correct"] and fn(r))
        ua = sum(1 for r in unk if r["matched"] and fn(r))
        print("    %-8s 正确 %3d/%3d 串货 %d 未知放行 %d" % (scen, good, len(real), wrong, ua))
