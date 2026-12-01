"""QE 的用法细化：QE 只能当“第二意见”，门限仍用原始分数，或提高绝对门槛。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from _exp_scoring import CACHE, load_db  # noqa: E402
from _exp_upload import UNKS, score_map  # noqa: E402

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y, MISS = z["q"], list(z["y"]), int(z["miss"])
UNK_REAL = [(fn, u) for fn, u in UNKS if "huaxi" not in fn]


def qe_vec(q, a):
    sims = MAT @ q
    j = int(np.argmax(sims))
    qq = q + a * MAT[j]
    return qq / (np.linalg.norm(qq) + 1e-8)


def raw_and_qe(q, a):
    r = score_map(q, MAT, IDS, "max")
    e = score_map(qe_vec(q, a), MAT, IDS, "max")
    return r, e


def top2(sc):
    o = sorted(sc.items(), key=lambda kv: -kv[1])
    return o[0][0], o[0][1], (o[1][1] if len(o) > 1 else 0.0)


def evaluate(a, thr, margin, use="qe_gate", thr_raw=0.62, margin_raw=0.03):
    c = w = rj = up = 0
    for q, y in zip(Q, Y):
        rr, ee = raw_and_qe(q, a)
        raw_l, raw_s, raw_s2 = top2(rr)
        qe_l, qe_s, qe_s2 = top2(ee)
        if use == "qe_gate":
            ok = qe_s >= thr and qe_s - qe_s2 >= margin
            lab = qe_l
        elif use == "qe_label_raw_gate":
            ok = raw_s >= thr_raw and raw_s - raw_s2 >= margin_raw
            lab = qe_l
        elif use == "raw_label_qe_gate":
            ok = qe_s >= thr and qe_s - qe_s2 >= margin
            lab = raw_l
        else:
            ok = False
            lab = raw_l
        if ok:
            c += 1 if lab == y else 0
            w += 0 if lab == y else 1
        else:
            rj += 1
    for _, u in UNK_REAL:
        rr, ee = raw_and_qe(u, a)
        raw_l, raw_s, raw_s2 = top2(rr)
        qe_l, qe_s, qe_s2 = top2(ee)
        if use == "qe_gate":
            ok = qe_s >= thr and qe_s - qe_s2 >= margin
        elif use == "qe_label_raw_gate":
            ok = raw_s >= thr_raw and raw_s - raw_s2 >= margin_raw
        elif use == "raw_label_qe_gate":
            ok = qe_s >= thr and qe_s - qe_s2 >= margin
        else:
            ok = False
        up += 1 if ok else 0
    print("a=%.2f %-18s thr=%.2f margin=%.2f -> 正确=%3d 串货=%d 拒识=%2d 准确率=%5.1f%% 未知放行=%d"
          % (a, use, thr, margin, c, w, rj, 100.0 * c / (len(Y) + MISS), up))


print("A. QE 当门限（提高绝对门槛 + 更大 margin）")
for a in (0.15, 0.3):
    for thr, mg in ((0.90, 0.05), (0.92, 0.05), (0.92, 0.08), (0.95, 0.05)):
        evaluate(a, thr, mg, "qe_gate")

print("\nB. QE 只用来定标签，门限仍用原始 0.62/0.03")
for a in (0.15, 0.3, 0.45):
    evaluate(a, 0, 0, "qe_label_raw_gate")

print("\nC. 标签用原始 top1，门限用 QE（同 A）")
for a in (0.3,):
    for thr, mg in ((0.90, 0.05), (0.92, 0.05)):
        evaluate(a, thr, mg, "raw_label_qe_gate")
