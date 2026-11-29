# -*- coding: utf-8 -*-
"""验证：特写图与原始实拍图的识别结果。"""
import os
import requests

BASE = "http://127.0.0.1:8000"
D = r"C:\Users\芦靖琪\Desktop\智慧商超\docs\real_products"
SRC = r"C:\Users\芦靖琪\Downloads"

TESTS = [
    ("特写-光明鲜牛奶", os.path.join(D, "光明鲜牛奶.jpg")),
    ("特写-新希望牛奶", os.path.join(D, "新希望牛奶.jpg")),
    ("特写-相印手帕纸", os.path.join(D, "相印手帕纸.jpg")),
    ("特写-维达抽纸", os.path.join(D, "维达抽纸.jpg")),
    ("原图-143146(光明)", os.path.join(SRC, "IMG_20261127_143146.jpg")),
    ("原图-143149(新希望)", os.path.join(SRC, "IMG_20261127_143149.jpg")),
    ("原图-143152(相印)", os.path.join(SRC, "IMG_20261127_143152.jpg")),
    ("原图-143156(维达)", os.path.join(SRC, "IMG_20261127_143156.jpg")),
]

for name, path in TESTS:
    with open(path, "rb") as fh:
        r = requests.post(BASE + "/api/detect", files={"image": fh}, timeout=120)
    j = r.json()
    print(f"\n{name}  框数={j['count']} 耗时={j['elapsed']}s")
    for it in j["items"][:6]:
        print("   ", it["status"], it.get("name"), round(it.get("score", 0), 3),
              "votes", it.get("votes"), it["bbox"])
