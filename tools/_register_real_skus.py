# -*- coding: utf-8 -*-
"""把 4 张实拍商品按用户给的价格注册进系统（走 /api/register）。"""
import requests

BASE = "http://127.0.0.1:8000"
D = r"C:\Users\芦靖琪\Desktop\智慧商超\docs\real_products"

ITEMS = [
    ("SKU027", "光明新鲜牧场牛乳950ml", 9.9, "950mL 盒", "光明鲜牛奶.jpg"),
    ("SKU028", "新希望华西高钙鲜牛乳900ml", 9.9, "900mL 盒", "新希望牛奶.jpg"),
    ("SKU029", "心相印茶语经典手帕纸", 1.0, "小包", "相印手帕纸.jpg"),
    ("SKU030", "维达抽纸", 4.0, "1包", "维达抽纸.jpg"),
]

for sku_id, name, price, pack, fn in ITEMS:
    with open(D + "\\" + fn, "rb") as fh:
        r = requests.post(BASE + "/api/register",
                          data={"sku_id": sku_id, "name": name, "price": price, "pack": pack},
                          files={"files": (fn, fh, "image/jpeg")}, timeout=120)
    print(sku_id, r.status_code, r.text[:300])
