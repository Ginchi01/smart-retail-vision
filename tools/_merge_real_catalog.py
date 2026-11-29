# -*- coding: utf-8 -*-
"""把 4 个实拍 SKU 正式并入演示商品库：catalog.json + registration2 图片。"""
import json
import os
import shutil

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
SRC = os.path.join(ROOT, "docs", "real_products")
AUG = os.path.join(SRC, "aug")
CAT = os.path.join(ROOT, "dataset", "catalog.json")
REG = os.path.join(ROOT, "dataset", "registration2")
LEGACY = os.path.join(ROOT, "dataset", "sku_meta.json")

PAIRS = [
    ("SKU027", "光明新鲜牧场牛乳950ml", 9.9, "950mL 盒", "光明鲜牛奶.jpg"),
    ("SKU028", "新希望华西高钙鲜牛乳900ml", 9.9, "900mL 盒", "新希望牛奶.jpg"),
    ("SKU029", "心相印茶语经典手帕纸", 1.0, "小包", "相印手帕纸.jpg"),
    ("SKU030", "维达抽纸", 4.0, "1包", "维达抽纸.jpg"),
]

cat = json.load(open(CAT, encoding="utf-8"))
have = {c["sku_id"] for c in cat}
for sid, name, price, pack, fn in PAIRS:
    d = os.path.join(REG, sid)
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(os.path.join(SRC, fn), os.path.join(d, "01.jpg"))
    for i, f in enumerate(sorted(os.listdir(AUG))):
        if f.startswith(sid + "_"):
            shutil.copyfile(os.path.join(AUG, f), os.path.join(d, "%02d_%s" % (i + 2, f)))
    if sid not in have:
        cat.append({"sku_id": sid, "name": name, "price": price, "pack": pack,
                    "dir": "real_products"})
json.dump(cat, open(CAT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("catalog skus", len(cat), [c["sku_id"] for c in cat[-4:]])

# 旧的 8 SKU meta 不该混入新条目，回退
legacy = json.load(open(LEGACY, encoding="utf-8"))
legacy = [m for m in legacy if m.get("sku") not in {p[0] for p in PAIRS}]
json.dump(legacy, open(LEGACY, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("legacy meta", len(legacy))
