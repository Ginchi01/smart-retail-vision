# -*- coding: utf-8 -*-
"""为实拍商品生成多视角/光照变体，并通过 /api/register 追加特征（提升投票票数）。"""
import io
import os
import requests
from PIL import Image, ImageEnhance, ImageFilter

BASE = "http://127.0.0.1:8000"
D = r"C:\Users\芦靖琪\Desktop\智慧商超\docs\real_products"
OUT = os.path.join(D, "aug")
os.makedirs(OUT, exist_ok=True)

SKUS = [
    ("SKU027", "光明鲜牛奶.jpg"),
    ("SKU028", "新希望牛奶.jpg"),
    ("SKU029", "相印手帕纸.jpg"),
    ("SKU030", "维达抽纸.jpg"),
]

VARIANTS = [
    ("b085", lambda im: ImageEnhance.Brightness(im).enhance(0.85)),
    ("b115", lambda im: ImageEnhance.Brightness(im).enhance(1.15)),
    ("r3", lambda im: im.rotate(3, expand=False, resample=Image.BICUBIC)),
    ("r-3", lambda im: im.rotate(-3, expand=False, resample=Image.BICUBIC)),
    ("sharp", lambda im: ImageEnhance.Sharpness(im).enhance(1.6)),
    ("blur", lambda im: im.filter(ImageFilter.GaussianBlur(1.2))),
]

for sku, fn in SKUS:
    im = Image.open(os.path.join(D, fn)).convert("RGB")
    im.thumbnail((900, 900))
    for tag, op in VARIANTS:
        v = op(im)
        path = os.path.join(OUT, f"{sku}_{tag}.jpg")
        v.save(path, quality=90)
        with open(path, "rb") as fh:
            r = requests.post(BASE + "/api/register",
                              data={"sku_id": sku},
                              files={"files": (os.path.basename(path), fh, "image/jpeg")},
                              timeout=120)
        print(sku, tag, r.status_code, r.json().get("added"), r.json().get("feature_count"))
