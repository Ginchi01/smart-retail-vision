"""库变密后未知件最高分被抬高（加样本后 u04 伊利整箱 0.79 混进 SKU012）。
这里比较几种「每个 SKU 的打分口径」，看谁能把真件与未知件重新拉开：
  max        —— 现口径：该 SKU 全库最高分
  top2mean   —— 该 SKU 最高的 2 条样本取均值（未知件通常只有 1 条邻居能对上，第二条就掉）
  top3mean   —— 前 3 条均值
  max_minus2 —— 最高分 - 该 SKU 第二高分（要求"多条样本都像"，只有一条像的分会掉）
  mix        —— 0.5*max + 0.5*top2mean
指标：真件用「正确 SKU 自己的分」看下限分位，未知件用「全库最高分」看上限，gap 越大越好。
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
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

z = np.load(os.path.join(ROOT, "dataset", "_exp_q.npz"))
Q, Y = z["q"], np.array(list(z["y"]))
BASE = os.path.join(ROOT, "app", "data", "smartmarket.db")

import sqlite3  # noqa: E402

conn = sqlite3.connect(BASE)
rows = conn.execute("SELECT sku_id, vec, dim FROM feature").fetchall()
conn.close()
MAT = np.stack([np.frombuffer(r[1], np.float32) for r in rows])
IDS = [r[0] for r in rows]
CLASSES = sorted(set(IDS))
SEL = {c: np.array([i for i, s in enumerate(IDS) if s == c]) for c in CLASSES}


def load_unknown():
    ext = FeatureExtractor()
    out = []
    d = os.path.join(ROOT, "dataset", "_unknown")
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith((".jpg", ".png")) or fn.lower().startswith("real_huaxi"):
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(d, fn), np.uint8), cv2.IMREAD_COLOR)
        dets = detect_yolo(img, conf=0.30)
        if not dets:
            continue
        b = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        out.append((fn, ext.extract_one(upright_crop(img, b.box))))
    return out


UNKS = load_unknown()
UQ = np.stack([u for _, u in UNKS])
print("基库 %d 条 / %d SKU，查询 %d 条，目录外 %d 张" % (len(IDS), len(CLASSES), len(Q), len(UQ)))


def sku_scores(S, mat_ids, mode):
    """S: (n, N) 相似度；返回 (n, C)"""
    out = np.zeros((len(S), len(CLASSES)), np.float32)
    sel = {c: np.array([i for i, s in enumerate(mat_ids) if s == c]) for c in CLASSES}
    for j, c in enumerate(CLASSES):
        sub = S[:, sel[c]]
        if mode == "max":
            out[:, j] = sub.max(1)
        elif mode == "top2mean":
            k = min(2, sub.shape[1])
            out[:, j] = np.sort(sub, 1)[:, -k:].mean(1)
        elif mode == "top3mean":
            k = min(3, sub.shape[1])
            out[:, j] = np.sort(sub, 1)[:, -k:].mean(1)
        elif mode == "max_minus2":
            if sub.shape[1] >= 2:
                s2 = np.sort(sub, 1)
                out[:, j] = s2[:, -1] - s2[:, -2]
            else:
                out[:, j] = sub[:, 0]
        elif mode == "mix":
            k = min(2, sub.shape[1])
            out[:, j] = 0.5 * sub.max(1) + 0.5 * np.sort(sub, 1)[:, -k:].mean(1)
    return out


def report(tag, SC_true_idx, SC_all, unk_all):
    """SC_*: (n, C) 分数矩阵。真件：正确类得分；未知：全库最高。"""
    ts = np.array([SC_all[i, c] for i, c in enumerate(SC_true_idx)])
    m_true = np.array([SC_all[i, c] - np.max(np.delete(SC_all[i], c)) for i, c in enumerate(SC_true_idx)])
    us = unk_all.max(1)
    print("  %-24s 真件分 p1=%.3f p5=%.3f | 未知最高=%.3f | gap(p1-未知)=%+.3f"
          % (tag, np.percentile(ts, 1), np.percentile(ts, 5), us.max(),
             np.percentile(ts, 1) - us.max()))


def scen(name, mat, ids):
    S = Q @ mat.T
    SU = UQ @ mat.T
    H = S @ A_solve(mat, ids)
    HU = SU @ A_solve(mat, ids)
    idx = [CLASSES.index(y) for y in Y]
    print("\n==== %s（库 %d 条）====" % (name, len(ids)))
    for mode in ("max", "top2mean", "top3mean", "max_minus2", "mix"):
        SC = sku_scores(S, ids, mode)
        SCU = sku_scores(SU, ids, mode)
        report(mode, idx, SC, SCU)


def A_solve(mat, ids):
    key = (len(ids), ids[0], ids[-1])
    if key in _AC:
        return _AC[key]
    Yoh = np.zeros((len(ids), len(CLASSES)), np.float32)
    for i, s in enumerate(ids):
        Yoh[i, CLASSES.index(s)] = 1
    A = np.linalg.solve(mat @ mat.T + np.eye(len(ids)), Yoh)
    _AC[key] = A
    return A


_AC = {}
scen("基库 224", MAT, IDS)

for seed in (20261202, 3, 11, 29):
    rng = np.random.default_rng(seed)
    up, te = [], []
    for s in CLASSES:
        pos = np.where(Y == s)[0]
        rng.shuffle(pos)
        k = max(2, int(round(len(pos) * 0.30)))
        up.extend(pos[:k])
        te.extend(pos[k:])
    mat = np.vstack([MAT, Q[up]])
    ids = IDS + [Y[i] for i in up]
    # 每个 SKU 上限 12 条（与线上门控一致）
    keep = []
    cnt = {}
    for i, s in enumerate(ids):
        cnt[s] = cnt.get(s, 0) + 1
        if cnt[s] <= 12:
            keep.append(i)
    mat, ids = mat[keep], [ids[i] for i in keep]
    Qs, Ys = Q[te], [Y[i] for i in te]
    S = Qs @ mat.T
    SU = UQ @ mat.T
    A = A_solve(mat, ids)
    H, HU = S @ A, SU @ A
    idx = [CLASSES.index(y) for y in Ys]
    print("\n==== 加样本 seed=%d（库 %d 条，测试 %d 条）====" % (seed, len(ids), len(Ys)))
    for mode in ("max", "top2mean", "top3mean", "max_minus2", "mix"):
        report(mode, idx, sku_scores(S, ids, mode), sku_scores(SU, ids, mode))
