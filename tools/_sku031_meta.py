# -*- coding: utf-8 -*-
"""打印 feature 表结构与 SKU031 的 4 条记录元信息。"""
import os, sqlite3, json

c = sqlite3.connect(os.path.join("app", "data", "smartmarket.db"))
print("feature 列:", [d[1] for d in c.execute("pragma table_info(feature)")])
cur = c.execute("select * from feature where sku_id='SKU031'")
for row in cur:
    cols = [d[0] for d in cur.description]
    print({k: (v if not isinstance(v, bytes) else "<%d bytes>" % len(v)) for k, v in zip(cols, row)})
