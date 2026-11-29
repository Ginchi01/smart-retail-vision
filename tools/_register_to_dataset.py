# -*- coding: utf-8 -*-
"""把实拍商品登记到数据集（便于新库重新 seed），并追加到 sku_meta.json。"""
import json
import os
import shutil

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
SRC = os.path.join(ROOT, "docs", "real_products")
AUG = os.path.join(SRC, "aug")
REG = os.path.join(ROOT, "dataset", "registration3")
META = os.path.join(ROOT, "dataset", "sku_meta.json")

PAIRS = [
    ("SKU027", "光明新鲜牧场牛乳950ml", 9.9, "950mL 盒", "光明鲜牛奶.jpg"),
    ("SKU028", "新希望华西高钙鲜牛乳900ml", 9.9, "900mL 盒", "新希望牛奶.jpg"),
    ("SKU029", "心相印茶语经典手帕纸", 1.0, "小包", "相印手帕纸.jpg"),
    ("SKU030", "维达抽纸", 4.0, "1包", "维达抽纸.jpg"),
]

for sid, name, price, pack, fn in PAIRS:
    d = os.path.join(REG, sid)
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(os.path.join(SRC, fn), os.path.join(d, "01.jpg"))
    for i, f in enumerate(sorted(os.listdir(AUG))):
        if f.startswith(sid + "_"):
            shutil.copyfile(os.path.join(AUG, f), os.path.join(d, "%02d_%s" % (i + 2, f)))

meta = json.load(open(META, encoding="utf-8"))
have = {m.get("sku") for m in meta}
for sid, name, price, pack, _ in PAIRS:
    if sid not in have:
        meta.append({"sku": sid, "name": name, "price": price, "pack": pack})
json.dump(meta, open(META, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("meta skus", len(meta))
print("registration folders", sorted(os.listdir(REG)))
