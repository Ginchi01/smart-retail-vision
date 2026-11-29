# -*- coding: utf-8 -*-
"""打印生产库规模（SKU 数 / 特征条数 / 维度 / 阈值相关配置）。"""
import sqlite3, sys, os

db = sys.argv[1] if len(sys.argv) > 1 else os.path.join("app", "data", "smartmarket.db")
c = sqlite3.connect(db)
tables = [r[0] for r in c.execute("select name from sqlite_master where type='table'")]
print("tables:", tables)
for t in tables:
    try:
        n = c.execute("select count(*) from %s" % t).fetchone()[0]
        print("%-14s %d 行" % (t, n))
    except Exception as e:
        print(t, "err", e)
