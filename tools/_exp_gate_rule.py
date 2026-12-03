# -*- coding: utf-8 -*-
"""量化「低分需要更大领先幅度」这条规则的收益与代价。

- 真商品：462 件测试集 + 32 张真实照片
- 目录外：11 张（must be rejected）
规则：score < S 时必须 margin ≥ M（S=0.80, M=0.055 为候选）
用法：python tools\\_exp_gate_rule.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import _exp_accuracy as X  # noqa: E402
from _exp_accuracy2 import load_extra, skumax  # noqa: E402

SIZE, PW, CW = 384, 0.5, 0.45


def load_LQ():
    lg, lsm, lc, lsku = X.load_library(SIZE)
    qg, qsm, qc, qgt, _ = X.load_queries(SIZE)
    L = X.combine(lg, lsm, lc, PW, CW)
    Q = X.combine(qg, qsm, qc, PW, CW)
    return L, lsku, Q, qgt


def main():
    L, lsku, Q, qgt = load_LQ()
    e = load_extra(SIZE)
    U = X.combine(e["ug"], e["ust"], e["uc"], PW, CW)
    R = X.combine(e["rg"], e["rst"], e["rc"], PW, CW)
    for tag, S, M in (("现状 0.62/0.03", 0.0, 0.03), ("低分要 0.055（S=0.80）", 0.80, 0.055),
                      ("低分要 0.05（S=0.78）", 0.78, 0.05), ("低分要 0.06（S=0.82）", 0.82, 0.06)):
        def gate(ss, mm):
            return (ss >= 0.62) & ((mm >= M) if S == 0.0 else ((ss >= S) | (mm >= M)))
        p, s1, mg, _ = skumax(L, lsku, Q, thr=0.0, margin=0.0)
        ok = np.array([(x == g) for x, g in zip(p, qgt)])
        acc = gate(s1, mg) & ok
        wrong = (gate(s1, mg) & ~ok).sum()
        up, us, um, _ = skumax(L, lsku, U, thr=0.0, margin=0.0)
        uacc = gate(us, um)
        rp, rs, rm, _ = skumax(L, lsku, R, thr=0.0, margin=0.0)
        rok = np.array([(x == g) for x, g in zip(rp, e["rsku"])])
        racc = gate(rs, rm) & rok
        rbad = (gate(rs, rm) & ~rok).sum()
        print("%-22s 闭集 正确 %3d 串%d | 目录外误放行 %d/11 | 真实 正确 %2d/32 串%d"
              % (tag, acc.sum(), wrong, uacc.sum(), racc.sum(), rbad))
        if S > 0:
            lost = int((gate(s1, mg) == False).sum() - (np.array([(s1[i] >= 0.62 and mg[i] >= 0.03) for i in range(len(s1))]) == False).sum())
            print("      （与现状相比，闭集少收 %d 件、目录外少放行 %d 张）"
                  % (int((((s1 >= 0.62) & (mg >= 0.03) & ok).sum()) - acc.sum()),
                     int(((us >= 0.62) & (um >= 0.03)).sum() - uacc.sum())))


if __name__ == "__main__":
    main()
