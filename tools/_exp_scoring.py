"""打分方式对比实验：基线余弦 vs 去中心化 vs 白化 vs top-k 均值，全部在 463 件 test 集上算。

用法：
    python tools/_exp_scoring.py            # 首次会算 query 特征并缓存到 dataset/_exp_q.npz
    python tools/_exp_scoring.py --rebuild  # 强制重算缓存

输出：每种打分方式在若干 (threshold, margin) 下的 正确 / 串货 / 拒识 / 漏检。
"""
import argparse
import json
import os
import sqlite3
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop          # noqa: E402
from core.feature import FeatureExtractor    # noqa: E402
from core.segment import detect_yolo, _iou   # noqa: E402

TEST_DIR = os.path.join(ROOT, "dataset", "yolo", "images", "test")
META = os.path.join(ROOT, "dataset", "yolo", "meta.json")
DB = os.path.join(ROOT, "app", "data", "smartmarket.db")
CACHE = os.path.join(ROOT, "dataset", "_exp_q.npz")


def read_img(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("read fail %s" % path)
    return img


def norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_db():
    conn = sqlite3.connect(DB)
    rows = conn.execute("SELECT sku_id, vec FROM feature ORDER BY id").fetchall()
    conn.close()
    mat = np.stack([np.frombuffer(v, dtype=np.float32) for _, v in rows])
    ids = [s for s, _ in rows]
    return norm(mat.astype(np.float32)), ids


def build_queries():
    meta = json.load(open(META, encoding="utf-8"))
    if isinstance(meta, dict) and "test" in meta:
        meta = meta["test"]
    files = sorted(os.listdir(TEST_DIR))
    ext = FeatureExtractor(device="cuda" if _cuda() else "cpu")
    qs, ys, miss = [], [], 0
    for i, fn in enumerate(files):
        if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        gts = meta.get(fn) or meta.get(fn.replace("\\", "/"))
        if not gts:
            continue
        img = read_img(os.path.join(TEST_DIR, fn))
        dets = detect_yolo(img, conf=0.30)
        if not dets:
            miss += len(gts)
            continue
        crops, owners = [], []
        for g in gts:
            best, bi = None, 0.0
            for d in dets:
                v = _iou(d.bbox, g["bbox"])
                if v > bi:
                    bi, best = v, d
            if best is None or bi < 0.35:
                miss += 1
                continue
            crops.append(upright_crop(img, best.box))
            owners.append(g["sku_id"])
        if not crops:
            continue
        feats = ext.extract(crops, tta=True)
        qs.append(feats)
        ys.extend(owners)
        if (i + 1) % 20 == 0:
            print("  %d/%d images, %d queries, miss=%d" % (i + 1, len(files), sum(len(x) for x in qs), miss))
    q = np.concatenate(qs).astype(np.float32) if qs else np.zeros((0, 1), np.float32)
    np.savez_compressed(CACHE, q=q, y=np.array(ys), miss=miss)
    print("cache -> %s  q=%s miss=%d" % (CACHE, q.shape, miss))
    return q, ys, miss


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def evaluate(q, y, miss, mat, ids, mode, topk=5, thr=0.65, margin=0.07, sku_top=1,
             margin_high_score=1.0, margin_high=0.0, min_votes=2):
    """sku_top=3 表示每个 SKU 用 top-3 相似度的均值当分数。"""
    n = mat.shape[0]
    sku_set = sorted(set(ids))
    idx_by_sku = {s: [i for i, v in enumerate(ids) if v == s] for s in sku_set}
    correct = wrong = reject = 0
    for qi, yi in zip(q, y):
        sims = mat @ qi
        top = np.argsort(-sims)[:topk]
        agg = {}
        for r in top:
            s = ids[r]
            agg.setdefault(s, []).append(float(sims[r]))
        cands = sorted(agg.items(), key=lambda kv: -max(kv[1]))
        top1, sims1 = cands[0]
        sims2 = max(cands[1][1]) if len(cands) > 1 else 0.0
        if sku_top > 1:
            # 用该 SKU 全部行里前 sku_top 个相似度的均值作为分数（更稳，抗单条坏样本）
            pool = sorted([float(sims[i]) for i in idx_by_sku[top1]], reverse=True)[:sku_top]
            score = float(np.mean(pool))
            pool2 = sorted([float(sims[i]) for i in idx_by_sku[cands[1][0]]], reverse=True)[:sku_top] if len(cands) > 1 else [0.0]
            sims2 = float(np.mean(pool2))
        else:
            score = float(max(sims1))
        votes = len(agg[top1])
        if votes >= 2:
            ok = score >= thr and (score - sims2) >= margin
        else:
            ok = score >= max(thr, 0.80) and (score - sims2) >= margin
        if not ok and score >= margin_high_score and (score - sims2) >= margin_high:
            ok = True
        if not ok:
            reject += 1
        elif top1 == yi:
            correct += 1
        else:
            wrong += 1
    return correct, wrong, reject, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    mat0, ids = load_db()
    print("DB: %d rows, %d SKU, dim=%d" % (mat0.shape[0], len(set(ids)), mat0.shape[1]))

    if os.path.exists(CACHE) and not args.rebuild:
        z = np.load(CACHE)
        q0, y, miss = z["q"], list(z["y"]), int(z["miss"])
        print("cache loaded q=%s miss=%d" % (q0.shape, miss))
    else:
        q0, y, miss = build_queries()

    print("\n==== 打分方式对比（threshold/margin 按生产默认 0.65/0.07）====")
    print("%-28s %6s %6s %6s %6s %8s" % ("variant", "正确", "串货", "拒识", "漏检", "准确率"))
    total = len(y) + miss

    def run(name, mode, thr=0.65, margin=0.07, sku_top=1):
        r = evaluate(q0, y, miss, mode, ids, "", thr=thr, margin=margin, sku_top=sku_top)
        print("%-28s %6d %6d %6d %6d %7.1f%%" % ((name, ) + r + (100.0 * r[0] / total,)))
        return r

    mu = mat0.mean(axis=0, keepdims=True)
    centered = norm(mat0 - mu)
    qc = norm(q0 - mu)

    run("baseline cosine", mat0)
    # center 需要 query 也减同一个 mu，单独跑
    r = evaluate(qc, y, miss, centered, ids, "", thr=0.65, margin=0.07, sku_top=1)
    print("%-28s %6d %6d %6d %6d %7.1f%%" % (("center (DB mean)", ) + r + (100.0 * r[0] / total,)))

    std = mat0.std(axis=0, keepdims=True) + 1e-6
    wh = (mat0 - mu) / std
    wh = norm(wh)
    qw = norm((q0 - mu) / std)
    r = evaluate(qw, y, miss, wh, ids, "", thr=0.65, margin=0.07, sku_top=1)
    print("%-28s %6d %6d %6d %6d %7.1f%%" % (("center+diag-whiten", ) + r + (100.0 * r[0] / total,)))

    run("top3-mean cosine", mat0, sku_top=3)
    r = evaluate(qc, y, miss, centered, ids, "", thr=0.65, margin=0.07, sku_top=3)
    print("%-28s %6d %6d %6d %6d %7.1f%%" % (("center+top3-mean", ) + r + (100.0 * r[0] / total,)))

    print("\n==== 阈值扫描（baseline vs center）====")
    print("%-24s %-6s %-6s %6s %6s %6s %6s" % ("variant", "thr", "margin", "正确", "串货", "拒识", "准确率"))
    for name, qq, mm in (("baseline", q0, mat0), ("center", qc, centered), ("center+top3", qc, centered)):
        for thr in (0.58, 0.62, 0.65, 0.70):
            for margin in (0.03, 0.05, 0.07):
                st = 3 if name == "center+top3" else 1
                r = evaluate(qq, y, miss, mm, ids, "", thr=thr, margin=margin, sku_top=st)
                print("%-24s %-6.2f %-6.2f %6d %6d %6d %6.1f%%" % (name, thr, margin, r[0], r[1], r[2], 100.0 * r[0] / total))


if __name__ == "__main__":
    main()
