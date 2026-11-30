"""在数据库副本上验证入库质量控制：重复角度 / 跨 SKU 冲突 / 超上限替换。"""
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.db import FeatureDB  # noqa: E402
from _exp_scoring import CACHE, load_db  # noqa: E402

src = os.path.join(ROOT, "app", "data", "smartmarket.db")
tmp = os.path.join(tempfile.gettempdir(), "sm_gate_test.db")
shutil.copy(src, tmp)
db = FeatureDB(tmp)

MAT, IDS = load_db()
z = np.load(CACHE)
Q, Y = z["q"], list(z["y"])

print("初始：", db.feature_count(), "条")
sku28 = [i for i, s in enumerate(IDS) if s == "SKU028"]
v = MAT[sku28[0]]
print("同角度重复 ->", db.add_feature("SKU028", v, "test"))
print("跨 SKU 冲突 ->", db.add_feature("SKU027", v, "test"))

# 把某 SKU 补到 cap 上限：用它的真实 query 特征依次上传
s = "SKU004"
idx = [i for i, y in enumerate(Y) if y == s]
for q in idx[:20]:
    r = db.add_feature(s, Q[q], "test")
    print(r["status"], r["sku_count"], end=" | ")
print()
print("SKU004 现有：", db.count_feature_of(s), "（应为 12）")
# 替换后仍然能正常匹配自己
from _exp_upload import score_map  # noqa: E402
sc = sorted(score_map(v, db._mat, db._sku_of_row, "max").items(), key=lambda kv: -kv[1])
print("华西照片 top3：", [(k, round(x, 4)) for k, x in sc[:3]])
