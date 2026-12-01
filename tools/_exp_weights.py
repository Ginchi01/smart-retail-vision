"""特征分段权重实验：全局 1024 / 局部 6×1024 / 颜色 384，调局部与颜色的权重。

存库时：每块先 L2 归一化，再按权重缩放，最后整体 L2。
所以分段范数 = 权重 × sqrt(块数)。这里按旧权重反解，再按新权重重拼。
"""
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
OLD = (1.0, 0.5, 0.45)
D_G, D_L, D_C = 1024, 6 * 1024, 384


def reweight(v, new):
    g, l, c = v[:D_G], v[D_G:D_G + D_L], v[D_G + D_L:]
    g = g / (np.linalg.norm(g) + 1e-8) * new[0]
    l = l / (np.linalg.norm(l) + 1e-8) * new[1]
    c = c / (np.linalg.norm(c) + 1e-8) * new[2]
    out = np.concatenate([g, l, c])
    return out / (np.linalg.norm(out) + 1e-8)


def run(wl, wc, tag):
    mat = np.stack([reweight(v, (1.0, wl, wc)) for v in MAT]).astype(np.float32)
    qs = np.stack([reweight(v, (1.0, wl, wc)) for v in Q]).astype(np.float32)
    c = w = r = 0
    rej = []
    for i, (q, y) in enumerate(zip(qs, Y)):
        sc = sorted(score_map(q, mat, IDS, "max").items(), key=lambda kv: -kv[1])
        s1, v1 = sc[0]
        v2 = sc[1][1] if len(sc) > 1 else 0.0
        if v1 >= 0.62 and v1 - v2 >= 0.03:
            if s1 == y:
                c += 1
            else:
                w += 1
        else:
            r += 1
            rej.append(i)
    up = 0
    for _, u in UNK_REAL:
        qq = reweight(u, (1.0, wl, wc))
        sc = sorted(score_map(qq, mat, IDS, "max").items(), key=lambda kv: -kv[1])
        s1, v1 = sc[0]
        v2 = sc[1][1] if len(sc) > 1 else 0.0
        up += 1 if (v1 >= 0.62 and v1 - v2 >= 0.03) else 0
    acc = 100.0 * c / (len(Y) + MISS)
    print("%-22s 正确=%3d 串货=%d 拒识=%2d 准确率=%5.1f%% 未知放行=%d" % (tag, c, w, r, acc, up))
    return acc, rej


print("基线为 local 0.5 / color 0.45")
run(0.5, 0.45, "base")
for wl in (0.7, 1.0, 1.4, 1.8):
    run(wl, 0.45, "local=%.1f" % wl)
for wc in (0.6, 0.8, 1.1):
    run(0.5, wc, "color=%.2f" % wc)
for wl, wc in ((1.0, 0.6), (1.4, 0.6), (1.0, 0.8)):
    run(wl, wc, "local=%.1f color=%.1f" % (wl, wc))
