"""WCCN 细化：看剩下 2 条是谁、未知离门限多近、加样本多随机种子是否稳、要不要再接决胜头。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])
UNK = np.stack([u for fn, u in UNKS if "huaxi" not in fn])
CLASSES = sorted(set(IDS))


def norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def wccn_fit(M, ids, lam):
    Yoh = np.zeros((len(ids), len(CLASSES)), np.float32)
    for i, s in enumerate(ids):
        Yoh[i, CLASSES.index(s)] = 1
    cen = (Yoh.T @ norm(M)) / Yoh.sum(0, keepdims=True).T
    D = norm(M) - Yoh @ cen
    U, s, _ = np.linalg.svd(D @ D.T)
    s = np.maximum(s, 1e-9)
    A = U @ np.diag(1.0 / np.sqrt(s * s + lam)) @ U.T

    def f(X):
        Z = X @ D.T
        return norm(X / np.sqrt(lam) + (1.0 - 1.0 / np.sqrt(lam)) * ((Z @ A.T) @ D))
    return f


def sku_scores(X, M, ids):
    S = norm(X) @ norm(M).T
    out = np.full((X.shape[0], len(CLASSES)), -1.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(ids) if s == c])
        out[:, j] = S[:, sel].max(1)
    return out


lam = 0.1
f = wccn_fit(MAT, IDS, lam)
Qw, Mw, Uw = f(Q), f(MAT), f(UNK)
Sq, Su = sku_scores(Qw, Mw, IDS), sku_scores(Uw, Mw, IDS)

# 文件名映射：按 build_queries 的顺序（与缓存一致，461 条 query 顺序）
import json  # noqa: E402
from _exp_scoring import TEST_DIR, META, read_img, _iou  # noqa: E402
from core.segment import detect_yolo  # noqa: E402

meta = json.load(open(META, encoding="utf-8"))
if isinstance(meta, dict) and "test" in meta:
    meta = meta["test"]
fmap = []
for fn in sorted(os.listdir(TEST_DIR)):
    if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    gts = meta.get(fn) or meta.get(fn.replace("\\", "/"))
    if not gts:
        continue
    img = read_img(os.path.join(TEST_DIR, fn))
    dets = detect_yolo(img, conf=0.30)
    if not dets:
        continue
    for g in gts:
        bi, best = 0.0, None
        for d in dets:
            v = _iou(d.bbox, g["bbox"])
            if v > bi:
                bi, best = v, d
        if best is not None and bi >= 0.35:
            fmap.append(fn)

for thr in (0.58, 0.60, 0.61, 0.62):
    top = Sq.argmax(1)
    v1 = Sq.max(1)
    v2 = np.sort(Sq, 1)[:, -2]
    ok = (v1 >= thr) & (v1 - v2 >= 0.03)
    good = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] == y)
    bad = sum(1 for a, t, y in zip(ok, top, Y) if a and CLASSES[t] != y)
    rej = [(i, CLASSES[t], float(v1[i]), float(v2[i]), fmap[i]) for i, a, t in zip(range(len(ok)), ok, top) if not a]
    print("wccn lam=%.1f thr=%.2f 正确=%d 串货=%d 拒识=%d | 未知放行=%d 未知最大分=%.3f 最大margin=%.3f"
          % (lam, thr, good, bad, len(rej), int(((Su.max(1) >= thr) & (Su.max(1) - np.sort(Su, 1)[:, -2] >= 0.03)).sum()),
             Su.max(), (Su.max(1) - np.sort(Su, 1)[:, -2]).max()))
    if thr in (0.60, 0.62):
        for r in rej:
            print("   拒识 idx=%d top=%s score=%.4f margin=%.4f 文件=%s" % r)

print("\n未知逐张（lam=0.1, thr=0.60）")
for i, (fn, u) in enumerate([(fn, u) for fn, u in UNKS if "huaxi" not in fn]):
    row = Su[i]
    t = row.argmax()
    print("  %-28s top=%s %.3f margin=%.3f" % (fn, CLASSES[t], row.max(), row.max() - np.sort(row)[-2]))
