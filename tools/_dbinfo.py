# -*- coding: utf-8 -*-
import sqlite3

for p in [r"C:\Users\芦靖琪\Desktop\智慧商超\app\data\smartmarket.db",
          r"C:\Users\芦靖琪\Desktop\智慧商超\dist\智慧商超\app\data\smartmarket.db"]:
    c = sqlite3.connect(p)
    tabs = [r[0] for r in c.execute("select name from sqlite_master where type='table'").fetchall()]
    print(p, tabs)
    for t in tabs:
        cols = [r[1] for r in c.execute("pragma table_info(%s)" % t).fetchall()]
        cnt = c.execute("select count(*) from %s" % t).fetchone()[0]
        print("   ", t, cnt, cols)
    c.close()
