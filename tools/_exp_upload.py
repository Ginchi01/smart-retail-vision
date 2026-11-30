"""模拟「用户自主上传样本」后的识别稳定性：
从 test 集里按 SKU 抽 30% 当作新上传的实拍样本追加进库，用剩下 70% + 11 张目录外商品，
比较几种更细的打分方式（单条 max / top-2 均值 / 原型）在扩容前后的准确率与误放行。
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402
from core.segment import detect_yolo  # noqa: E402
from _exp_scoring import CACHE, load_db, norm  # noqa: E402

UNK = os.path.join(ROOT, "dataset", "_unknown")
MAT, IDS = load_db()
SKU = sorted(set(IDS))
IDX = {s: np.array([i for i, v in enumerate(IDS) if v == s]) for s in SKU}

z = np.load(CACHE)
Q, Y, MISS = z["q"], list(z["y"]), int(z["miss"])
TOTAL = len(Y) + MISS

rng = np.random.default_rng(20261130)
upload_idx, test_idx = [], []
for s in SKU:
    pos = np.where(np.array(Y) == s)[0]
    if len(pos) == 0:
        continue
    rng.shuffle(pos)
    n_up = max(2, int(round(len(pos) * 0.30)))
    upload_idx.extend(pos[:n_up])
    test_idx.extend(pos[n_up:])

Q_UP, Y_UP = Q[upload_idx], [Y[i] for i in upload_idx]
Q_TE, Y_TE = Q[test_idx], [Y[i] for i in test_idx]
print("上传样本 %d 条，测试样本 %d 条（原 463 件，漏检 2）" % (len(Q_UP), len(Q_TE)))


def dedup(feats, labels, base_mat, base_ids, thr=0.985):
    """上传前跟库内已有样本比，cos >= thr 视为同一角度重复，不存。"""
    keep_f, keep_l = [], []
    mat = base_mat.copy()
    ids = list(base_ids)
    for f, l in zip(feats, labels):
        sims = mat @ f
        if sims.max() >= thr:
            continue
        keep_f.append(f)
        keep_l.append(l)
        mat = np.vstack([mat, f])
        ids.append(l)
    return np.stack(keep_f) if keep_f else np.zeros((0, mat.shape[1]), np.float32), keep_l


def prototypes(mat, ids, k=3, iters=6):
    """每 SKU 用最多 k 个原型（球面 k-means），抑制单条脏样本。"""
    P, PL = [], []
    for s in sorted(set(ids)):
        rows = mat[[i for i, v in enumerate(ids) if v == s]]
        n = rows.shape[0]
        kk = min(k, n)
        cent = rows[np.linspace(0, n - 1, kk).astype(int)].copy()
        for _ in range(iters):
            assign = (rows @ cent.T).argmax(axis=1)
            for j in range(kk):
                sel = rows[assign == j]
                if len(sel):
                    cent[j] = norm(sel.mean(axis=0, keepdims=True))[0]
        P.append(cent)
        PL.extend([s] * kk)
    return np.vstack(P).astype(np.float32), PL


def score_map(q, mat, ids, mode, k=2):
    sims = mat @ q
    out = {}
    for s in sorted(set(ids)):
        row = np.sort(sims[[i for i, v in enumerate(ids) if v == s]])[::-1]
        if mode == "max":
            out[s] = float(row[0])
        else:
            out[s] = float(row[:k].mean())
    return out


def evaluate(qs, ys, mat, ids, mode, thr=0.62, margin=0.03, topk=5):
    c = w = r = 0
    for q, y in zip(qs, ys):
        sc = score_map(q, mat, ids, mode, k=2 if mode == "top2" else 3 if mode == "top3" else 1)
        o = sorted(sc.items(), key=lambda kv: -kv[1])
        s1, v1 = o[0]
        v2 = o[1][1] if len(o) > 1 else 0.0
        if v1 >= thr and (v1 - v2) >= margin:
            if s1 == y:
                c += 1
            else:
                w += 1
        else:
            r += 1
    return c, w, r


def load_unknown():
    ext = FeatureExtractor()
    U = []
    for fn in sorted(os.listdir(UNK)):
        if not fn.lower().endswith((".jpg", ".png")):
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(UNK, fn), np.uint8), cv2.IMREAD_COLOR)
        dets = detect_yolo(img, conf=0.30)
        if not dets:
            continue
        d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        U.append((fn, ext.extract_one(upright_crop(img, d.box))))
    return U


UNKS = load_unknown()

print("\n==== A. 上传 30% 实拍样本后，各种打分在剩余测试集上的表现 ====")
print("%-26s %6s %6s %6s %6s %8s %8s" % ("库/打分", "库条数", "正确", "串货", "拒识", "准确率", "未知放行"))

def top2(q, mat, ids, mode):
    sc = sorted(score_map(q, mat, ids, mode).items(), key=lambda kv: -kv[1])
    v1 = sc[0][1]
    v2 = sc[1][1] if len(sc) > 1 else 0.0
    return sc[0][0], v1, v2


for name, base, base_ids, qs, ys in (
    ("原始库 224", MAT, IDS, Q_TE, Y_TE),
    ("扩容(不去重)", np.vstack([MAT, Q_UP]), IDS + Y_UP, Q_TE, Y_TE),
    ("扩容(去重 0.985)", None, None, Q_TE, Y_TE),
):
    if name.startswith("扩容(去重"):
        up_f, up_l = dedup(Q_UP, Y_UP, MAT, IDS)
        base = np.vstack([MAT, up_f]) if len(up_f) else MAT
        base_ids = IDS + up_l
        print("  （去重丢掉 %d/%d 条重复角度）" % (len(Q_UP) - len(up_f), len(Q_UP)))
    for mode in ("max", "top2", "top3"):
        c, w, r = evaluate(qs, ys, base, base_ids, mode)
        acc = 100.0 * c / (len(ys) + MISS)
        up = 0
        for _, u in UNKS:
            _, v1, v2 = top2(u, base, base_ids, mode)
            if v1 >= 0.62 and v1 - v2 >= 0.03:
                up += 1
        print("%-26s %6d %6d %6d %6d %7.1f%% %8d" % (
            name + "/" + mode, len(base_ids), c, w, r, acc, up))

print("\n==== B. 每 SKU 用 2~3 个原型（把同角度的冗余压掉）====")
up_f, up_l = dedup(Q_UP, Y_UP, MAT, IDS)
AUG = np.vstack([MAT, up_f]) if len(up_f) else MAT
AUG_IDS = IDS + up_l
for k in (1, 2, 3, 4):
    P, PL = prototypes(AUG, AUG_IDS, k=k)
    c, w, r = evaluate(Q_TE, Y_TE, P, PL, "max")
    up = 0
    for _, u in UNKS:
        sc = sorted(score_map(u, P, PL, "max").items(), key=lambda kv: -kv[1])
        if sc[0][1] >= 0.62 and sc[0][1] - sc[1][1] >= 0.03:
            up += 1
    print("原型 k=%d（%d 个向量）正确=%d 串货=%d 拒识=%d 准确率=%.1f%% 未知放行=%d" % (
        k, len(PL), c, w, r, 100.0 * c / (len(Y_TE) + MISS), up))
