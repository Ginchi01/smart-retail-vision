# -*- coding: utf-8 -*-
"""下载网络商品图到素材库（供后续扩库/特征增强使用），并按白底单主体做粗筛。"""
import io
import json
import os

import requests
from PIL import Image

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
OUT = os.path.join(ROOT, "dataset", "web_products")

ITEMS = [
    ("光明新鲜牧场950", "https://aka.doubaocdn.com/l/Tjuz2EgbqU"),
    ("光明新鲜牧场950_飞溅", "https://aka.doubaocdn.com/l/vtUXBVzJnU"),
    ("光明新鲜牧场950_斜置", "https://aka.doubaocdn.com/l/hHDAQU1DHM"),
    ("光明新鲜牧场950_双盒", "https://aka.doubaocdn.com/l/h2U9gU7V87"),
    ("光明新鲜牧场950_面包", "https://aka.doubaocdn.com/l/EKkyhlLzEr"),
    ("光明新鲜牧场950_双盒面包", "https://aka.doubaocdn.com/l/VfDsdcW8fg"),
    ("光明新鲜牧场950_立体", "https://aka.doubaocdn.com/l/WdIQsjQRAJ"),
    ("光明新鲜牧场950_背面", "https://aka.doubaocdn.com/l/AWY9KzUJl3"),
    ("光明新鲜牧场950_整箱", "https://aka.doubaocdn.com/l/vh9GZjE5Gc"),
    ("光明新鲜牧场950_早餐", "https://aka.doubaocdn.com/l/RdYsCAVtk4"),
    ("光明新鲜牧场950_双盒白底", "https://aka.doubaocdn.com/l/FgJwjHvcsE"),
    ("光明新鲜牧场950_单盒", "https://aka.doubaocdn.com/l/zZMUAdSzuq"),
    ("华西鲜牛奶900_背面", "https://aka.doubaocdn.com/l/cXsbqMzE4C"),
    ("华西牧场鲜牛奶900_场景", "https://aka.doubaocdn.com/l/8Oa1lKUT2J"),
    ("华西鲜牛奶900_正面", "https://aka.doubaocdn.com/l/KeUydXdH63"),
    ("新希望洪雅牧场200x10", "https://aka.doubaocdn.com/l/pS67uWCjKb"),
    ("新希望高钙瓶装整箱", "https://aka.doubaocdn.com/l/Xs33Gi6Fgj"),
    ("华西铂金24小时950", "https://aka.doubaocdn.com/l/b10tbVuNuU"),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    idx = []
    for name, url in ITEMS:
        try:
            c = requests.get(url, timeout=30).content
            im = Image.open(io.BytesIO(c)).convert("RGB")
        except Exception as e:
            print("fail", name, e)
            continue
        if min(im.size) < 180:
            print("skip small", name, im.size)
            continue
        fn = name + ".jpg"
        im.save(os.path.join(OUT, fn), quality=93)
        idx.append({"name": name, "file": fn, "size": im.size, "url": url})
        print("ok", fn, im.size)
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)
    print("共 %d 张 -> %s" % (len(idx), OUT))


if __name__ == "__main__":
    main()
