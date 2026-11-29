# -*- coding: utf-8 -*-
"""把 dist 库里新注册的 4 个实拍 SKU（含特征与封面）同步回源码库。"""
import os
import shutil
import sqlite3

DIST = r"C:\Users\芦靖琪\Desktop\智慧商超\dist\智慧商超\app\data"
SRC = r"C:\Users\芦靖琪\Desktop\智慧商超\app\data"
IDS = ("SKU027", "SKU028", "SKU029", "SKU030")

d = sqlite3.connect(os.path.join(DIST, "smartmarket.db"))
s = sqlite3.connect(os.path.join(SRC, "smartmarket.db"))

for sid in IDS:
    row = d.execute("select sku_id,name,price,pack,barcode,cover,created_at,updated_at from sku where sku_id=?", (sid,)).fetchone()
    if not row:
        print("missing", sid)
        continue
    s.execute("insert or replace into sku(sku_id,name,price,pack,barcode,cover,created_at,updated_at)"
              " values(?,?,?,?,?,?,?,?)", row)
    feats = d.execute("select sku_id,vec,dim,source,created_at from feature where sku_id=?", (sid,)).fetchall()
    s.execute("delete from feature where sku_id=?", (sid,))
    s.executemany("insert into feature(sku_id,vec,dim,source,created_at) values(?,?,?,?,?)", feats)
    print(sid, row[1], row[2], "features", len(feats))

s.commit()
print("src sku", s.execute("select count(*) from sku").fetchone()[0],
      "feature", s.execute("select count(*) from feature").fetchone()[0])

for sid in IDS:
    src = os.path.join(DIST, "covers", sid + ".jpg")
    if os.path.exists(src):
        os.makedirs(os.path.join(SRC, "covers"), exist_ok=True)
        shutil.copyfile(src, os.path.join(SRC, "covers", sid + ".jpg"))
        print("cover ok", sid)
d.close()
s.close()
