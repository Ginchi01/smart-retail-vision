# -*- coding: utf-8 -*-
"""列出 catalog.json 中全部 SKU（按 sku_id 排序），并标注特征条数。"""
import json, os, sqlite3, sys

cat = json.load(open(os.path.join("dataset", "catalog.json"), encoding="utf-8"))
items = cat["items"] if isinstance(cat, dict) and "items" in cat else cat
if isinstance(items, dict):
    items = list(items.values())
rows = []
for it in items:
    rows.append((it.get("sku_id") or it.get("id"), it.get("name"), it.get("price"), it.get("pack")))
c = sqlite3.connect(os.path.join("app", "data", "smartmarket.db"))
cnt = {r[0]: r[1] for r in c.execute("select sku_id, count(*) from feature")}
for r in sorted(rows, key=lambda x: str(x[0])):
    print("%s\t%s\t%s\t%s\t%s条" % (r[0], r[1], r[2], r[3], cnt.get(r[0], 0)))
print("合计 %d SKU，%d 条特征" % (len(rows), sum(cnt.values())))
