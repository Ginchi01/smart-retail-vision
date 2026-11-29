# -*- coding: utf-8 -*-
"""把 SKU031（华西铂金 24 小时 950ml）补进 dataset/catalog.json，保持与生产库一致。"""
import json, io, os

p = os.path.join("dataset", "catalog.json")
data = json.load(open(p, encoding="utf-8"))
if not any(it["sku_id"] == "SKU031" for it in data):
    data.append({"sku_id": "SKU031", "name": "华西铂金24小时鲜牛乳950ml",
                 "price": 19.9, "pack": "950ml", "dir": "real_products"})
    json.dump(data, io.open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已追加 SKU031，当前 %d 条" % len(data))
else:
    print("SKU031 已存在，共 %d 条" % len(data))
