"""检测端精细化：低置信度框能不能靠"识别很确定"来救？
对 463 件测试集，用 conf=0.10 检测，把 conf<0.30 的框单独拿去看：是命中真值还是假框，识别分是多少。
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + r"\app")
sys.path.insert(0, ROOT + r"\tools")

from _exp_scoring import TEST_DIR, META, load_db, _iou, upright_crop  # noqa: E402
from core.segment import detect_yolo  # noqa: E402
from core.feature import FeatureExtractor  # noqa: E402

MAT, IDS = load_db()
CLASSES = sorted(set(IDS))
sims = MAT @ MAT.T
ext = FeatureExtractor(device="cuda")
meta = json.load(open(META, encoding="utf-8"))
if isinstance(meta, dict) and "test" in meta:
    meta = meta["test"]


def match(x):
    S = MAT @ x
    sk = np.full(len(CLASSES), -9.0)
    for j, c in enumerate(CLASSES):
        sel = np.array([i for i, s in enumerate(IDS) if s == c])
        sk[j] = S[sel].max()
    o = np.argsort(-sk)
    return CLASSES[o[0]], float(sk[o[0]]), float(sk[o[0]] - sk[o[1]])


rows = []          # (file, conf, gt_sku or None, top, score, margin)
for fn in sorted(os.listdir(TEST_DIR)):
    if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    gts = meta.get(fn) or meta.get(fn.replace("\\", "/"))
    if not gts:
        continue
    img = cv2.imdecode(np.fromfile(os.path.join(TEST_DIR, fn), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        continue
    dets = detect_yolo(img, conf=0.10)
    # 先标记哪些框已经命中某个 gt（conf 0.30 已能覆盖的那批）
    det_gt = {}
    for gi, g in enumerate(gts):
        bi, bj = 0.0, None
        for k, d in enumerate(dets):
            v = _iou(d.bbox, g["bbox"])
            if v > bi:
                bi, bj = v, k
        if bj is not None and bi >= 0.35:
            det_gt.setdefault(bj, gi)
    low = [k for k, d in enumerate(dets) if d.score < 0.30]
    if not low:
        continue
    crops = [upright_crop(img, dets[k].box) for k in low]
    keep = [c for c in crops if c is not None]
    feats = ext.extract(keep, tta=True)
    it = iter(feats)
    for k in low:
        c = crops[low.index(k)]
        f = next(it) if c is not None else None
        if f is None:
            continue
        top, s, m = match(f)
        gi = det_gt.get(k)
        gt = gts[gi]["sku_id"] if gi is not None else None
        rows.append((fn, round(dets[k].score, 3), gt, top, round(s, 4), round(m, 4)))

np.save(os.path.join(ROOT, "dataset", "_exp_lowconf.npy"), np.array(rows, dtype=object), allow_pickle=True)
tp = [r for r in rows if r[2] is not None]
fp = [r for r in rows if r[2] is None]
print("conf<0.30 的框共 %d 个：命中真值 %d，假框 %d" % (len(rows), len(tp), len(fp)))
print("\n== 命中真值的（值得救）==")
for r in tp:
    print("  %-18s conf=%.3f 真值=%s 识别=%s %.4f margin %.4f %s"
          % (r[0], r[1], r[2], r[3], r[4], r[5], "对" if r[2] == r[3] else "错"))
print("\n== 假框 ==")
for r in fp:
    print("  %-18s conf=%.3f 识别=%s %.4f margin %.4f" % (r[0], r[1], r[3], r[4], r[5]))

print("\n== 规则扫描：conf<0.30 的框，要求识别分≥T 且 margin≥M 才收 ==")
for T in (0.70, 0.75, 0.80, 0.85):
    for M in (0.05, 0.08, 0.12):
        keep_tp = [r for r in tp if r[4] >= T and r[5] >= M]
        keep_fp = [r for r in fp if r[4] >= T and r[5] >= M]
        right = sum(1 for r in keep_tp if r[2] == r[3])
        print("  T=%.2f M=%.2f -> 救回真件 %d（其中判对 %d），新增假框 %d"
              % (T, M, len(keep_tp), right, len(keep_fp)))
