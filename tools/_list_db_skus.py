# -*- coding: utf-8 -*-
"""打印生产库每个 SKU 的特征条数、名称与价格。"""
import os, sqlite3

c = sqlite3.connect(os.path.join("app", "data", "smartmarket.db"))
cols = [d[1] for d in c.execute("pragma table_info(sku)")]
print("sku 列:", cols)
fc = {r[0]: r[1] for r in c.execute("select sku_id, count(*) from feature group by sku_id")}
q = "select %s from sku" % ",".join([col for col in ("sku_id", "name", "price", "pack") if col in cols])
for row in sorted(c.execute(q), key=lambda r: str(r[0])):
    print("%s\t%s\t%s\t%s\t%s条" % (row[0], row[1], row[2], row[3], fc.get(row[0], 0)))
print("合计 %d SKU / %d 条特征" % (len(fc) and c.execute("select count(*) from sku").fetchone()[0] or 0,
                                   sum(fc.values())))
