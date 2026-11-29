# -*- coding: utf-8 -*-
"""下载真实背景图（超市货架 / 木质桌面），供训练集合成使用。"""
import io
import os

import requests
from PIL import Image

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
OUT = os.path.join(ROOT, "dataset", "bg_real")
os.makedirs(OUT, exist_ok=True)

URLS = [
    "https://aka.doubaocdn.com/l/aV4AX5cObX",
    "https://aka.doubaocdn.com/l/Si3qEPTMeT",
    "https://aka.doubaocdn.com/l/92KfrXd9Oe",
    "https://aka.doubaocdn.com/l/l6LcOUj73W",
    "https://aka.doubaocdn.com/l/MHVrBZaKwK",
    "https://aka.doubaocdn.com/l/B6JWoiKdde",
    "https://aka.doubaocdn.com/l/mJAmumwZyK",
    "https://aka.doubaocdn.com/l/jmVErs6xgC",
    "https://aka.doubaocdn.com/l/xvHYIJ4Tbl",
    "https://aka.doubaocdn.com/l/BMV3aHUxC3",
    "https://aka.doubaocdn.com/l/MiLRxuasVi",
    "https://aka.doubaocdn.com/l/Ve7SLVGK2x",
]

ok = 0
for i, u in enumerate(URLS):
    try:
        r = requests.get(u, timeout=30)
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception as e:
        print(i, "fail", e)
        continue
    w, h = im.size
    if w < 400 or h < 280:
        print(i, "too small", im.size)
        continue
    if max(w, h) > 1600:
        k = 1600.0 / max(w, h)
        im = im.resize((int(w * k), int(h * k)), Image.LANCZOS)
    im.save(os.path.join(OUT, "bg_%02d.jpg" % i), quality=92)
    ok += 1
    print(i, "ok", im.size)
print("背景图", ok, "张 ->", OUT)
