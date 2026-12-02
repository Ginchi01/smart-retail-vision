"""头的低分放行线（HEAD_MIN_KNN=0.45）在库变密后成了漏洞（康师傅香辣桶 0.5706 被头补进乐事薯片）。
这里对整条判定链做参数扫描：阈值 0.62 / margin 0.03 + 头 + 近邻并列仲裁，
只动「头允许介入的最低 kNN 分」，看真件损失与未知件放行怎么换。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

import sqlite3  # noqa: E402

z = np.load(os.path.join(ROOT, "dataset", "_exp_q.npz"))
Q, Y = z["q"], np.array(list(z["y"]))

conn = sqlite3.connect(os.path.join(ROOT, "app", "data", "smartmarket.db"))
rows = conn.execute("SELECT sku_id, vec FROM feature").fetchall()
conn.close()
MAT = np.stack([np.frombuffer(r[1], np.float32) for r in rows])
IDS = [r[0] for r in rows]
CLASSES = sorted(set(IDS))

# 目录外特征（缓存，避免反复提特征）
UF = os.path.join(ROOT, "dataset", "_exp_unk.npz")
if os.path.exists(UF):
    zz = np.load(UF, allow_pickle=True)
    UQ, UF_NAMES = zz["q"], list(zz["names"])
else:
    import cv2
    from core.align import upright_crop
    from core.feature import FeatureExtractor
    from core.segment import detect_yolo
    ext = FeatureExtractor()
    d = os.path.join(ROOT, "dataset", "_unknown")
    UQ, UF_NAMES = [], []
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith((".jpg", ".png")) or fn.lower().startswith("real_huaxi"):
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(d, fn), np.uint8), cv2.IMREAD_COLOR)
        dets = detect_yolo(img, conf=0.30)
        if not dets:
            continue
        b = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        UQ.append(ext.extract_one(upright_crop(img, b.box)))
        UF_NAMES.append(fn)
    UQ = np.stack(UQ)
    np.savez(UF, q=UQ, names=np.array(UF_NAMES))
print("目录外 %d 张：%s" % (len(UQ), ", ".join(UF_NAMES)))


def head_of(mat, ids):
    Yoh = np.zeros((len(ids), len(CLASSES)), np.float32)
    for i, s in enumerate(ids):
        Yoh[i, CLASSES.index(s)] = 1
    return np.linalg.solve(mat @ mat.T + np.eye(len(ids)), Yoh)


def sku_max(S, ids):
    out = np.full((len(S), len(CLASSES)), -1.0, np.float32)
    for j, c in enumerate(CLASSES):
        sel = [i for i, s in enumerate(ids) if s == c]
        if sel:
            out[:, j] = S[:, sel].max(1)
    return out


def decide(S, SK, H, MIN_KNN=0.45, MIN_SAMPLES=3):
    n = S.shape[0]
    order = np.argsort(-SK, 1)
    top = order[:, 0]
    s1 = SK[np.arange(n), top]
    s2 = SK[np.arange(n), order[:, 1]] if SK.shape[1] > 1 else np.zeros(n)
    margin = s1 - s2
    ok = (s1 >= 0.62) & (margin >= 0.03)
    via = np.where(ok, 1, 0)  # 1=knn

    ht = H.argmax(1)
    h1 = H.max(1)
    hm = h1 - np.sort(H, 1)[:, -2]
    cnt = np.array([ids_count.get(CLASSES[k], 0) for k in range(len(CLASSES))])
    enough = cnt[ht] >= MIN_SAMPLES

    base_low = (~ok) & (s1 >= MIN_KNN) & enough
    # (a) 头与 kNN top1 一致
    r1 = base_low & (ht == top) & (h1 >= 0.20) & (hm >= 0.08)
    ok = ok | r1
    via = np.where(r1, 2, via)
    # (b) 近邻并列仲裁
    in_top2 = (ht == order[:, 0]) | (ht == order[:, 1])
    gap = SK[np.arange(n), ht]
    r2 = (~ok) & base_low & in_top2 & ((s1 - gap) <= 0.02) & (h1 >= 0.22) & (hm >= 0.10)
    ok = ok | r2
    via = np.where(r2, 3, via)
    final = np.where(r2, ht, top)
    return ok, final, via, s1, margin, h1, hm


ids_count = {}
for s in IDS:
    ids_count[s] = ids_count.get(s, 0) + 1


def evaluate(name, mat, ids, qs, ys):
    S = qs @ mat.T
    SK = sku_max(S, ids)
    H = S @ head_of(mat, ids)
    SU = UQ @ mat.T
    SKU_ = sku_max(SU, ids)
    HU = SU @ head_of(mat, ids)
    print("\n==== %s（库 %d 条）====" % (name, len(ids)))
    for mk in (0.45, 0.50, 0.55, 0.58, 0.60, 0.62):
        ok, fin, via, s1, mg, h1, hm = decide(S, SK, H, MIN_KNN=mk)
        good = int(sum(1 for a, t, y in zip(ok, fin, ys) if a and CLASSES[t] == y))
        bad = int(sum(1 for a, t, y in zip(ok, fin, ys) if a and CLASSES[t] != y))
        rej = int((~ok).sum())
        oku, fu, _, _, _, _, _ = decide(SU, SKU_, HU, MIN_KNN=mk)
        leak = [UF_NAMES[i] + "->" + CLASSES[fu[i]] for i in range(len(UF_NAMES)) if oku[i]]
        print("  MIN_KNN=%.2f 正确 %3d/%3d 串货 %d 拒识 %2d = %6.2f%% | 未知放行 %d %s"
              % (mk, good, len(ys), bad, rej, 100.0 * good / len(ys), len(leak), leak))


evaluate("基库 224", MAT, IDS, Q, Y)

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
    keep, cnt = [], {}
    for i, s in enumerate(ids):
        cnt[s] = cnt.get(s, 0) + 1
        if cnt[s] <= 12:
            keep.append(i)
    mat, ids = mat[keep], [ids[i] for i in keep]
    ids_count = {}
    for s in ids:
        ids_count[s] = ids_count.get(s, 0) + 1
    evaluate("加样本 seed=%d" % seed, mat, ids, Q[te], [Y[i] for i in te])
