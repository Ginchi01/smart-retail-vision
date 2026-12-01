"""用线上的 db.match（含决胜头）跑一遍缓存测试集与目录外商品，确认 98.9% / 0 串货 / 0 误放行。"""
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.db import FeatureDB  # noqa: E402
from _exp_scoring import CACHE  # noqa: E402
from _exp_upload import UNKS  # noqa: E402

DB = os.path.join(ROOT, "app", "data", "smartmarket.db")
tmp = os.path.join(tempfile.gettempdir(), "sm_head_test.db")
shutil.copy(DB, tmp)
db = FeatureDB(tmp)

z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])
miss = int(z["miss"])

c = w = r = 0
via_head = 0
for q, y in zip(Q, Y):
    m = db.match(q)
    if m["status"] == "matched":
        if m["via"] == "head":
            via_head += 1
        if m["sku_id"] == y:
            c += 1
        else:
            w += 1
    else:
        r += 1
print("测试集：正确=%d 串货=%d 拒识=%d 漏检=%d 准确率=%.1f%%（其中头救回 %d）"
      % (c, w, r, miss, 100.0 * c / (len(Y) + miss), via_head))

print("\n目录外（11 张，华西是自家商品）")
up = 0
for fn, u in UNKS:
    m = db.match(u)
    ok = m["status"] == "matched"
    if ok and "huaxi" not in fn:
        up += 1
    print("  %-24s %-7s score=%.3f margin=%.3f head=%.3f/%.3f via=%s" % (
        fn[:22], m["status"], m.get("score", 0), m.get("margin", 0),
        m.get("head_conf", 0), m.get("head_margin", 0), m.get("via", "")))
print("真实目录外误放行 =", up)

print("\n头统计：样本数", db._mat.shape[0], "类别", len(db._ensure_head()[1]), "λ", db.HEAD_LAMBDA)
