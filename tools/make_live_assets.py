# -*- coding: utf-8 -*-
"""生成实时演示用的“摄像头画面”素材：台面背景 + 三个商品抠图。"""
import os
import json
import random
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "demo", "live_assets")
os.makedirs(OUT, exist_ok=True)
W, H = 1280, 720

# ---------------- 台面背景 ----------------
bg = Image.new("RGB", (W, H), "#e9ecea")
d = ImageDraw.Draw(bg)
# 墙面渐变
for y in range(0, 470):
    k = y / 470
    c = (int(233 - 18 * k), int(236 - 18 * k), int(234 - 16 * k))
    d.line([(0, y), (W, y)], fill=c)
# 台面
top = 430
for y in range(top, H):
    k = (y - top) / (H - top)
    c = (int(176 - 26 * k), int(158 - 24 * k), int(136 - 20 * k))
    d.line([(0, y), (W, y)], fill=c)
# 台面纹理
random.seed(3)
for _ in range(90):
    y = random.randint(top + 6, H - 4)
    x0 = random.randint(-40, W)
    ln = random.randint(80, 420)
    d.line([(x0, y), (x0 + ln, y)], fill=(int(168 + random.randint(-8, 8)),
                                           int(150 + random.randint(-8, 8)),
                                           int(128 + random.randint(-8, 8))), width=1)
# 台面边缘高光
d.line([(0, top), (W, top)], fill=(214, 208, 196), width=3)
d.line([(0, top + 2), (W, top + 2)], fill=(150, 136, 118), width=2)
# 木纹模糊，避免太“贴图”
wood = bg.crop((0, top, W, H)).filter(ImageFilter.GaussianBlur(1.2))
bg.paste(wood, (0, top))
# 轻微暗角
vig = Image.new("L", (W, H), 0)
dv = ImageDraw.Draw(vig)
dv.ellipse([-W * 0.35, -H * 0.35, W * 1.35, H * 1.35], fill=255)
vig = vig.filter(ImageFilter.GaussianBlur(120))
dark = Image.new("RGB", (W, H), (32, 34, 32))
bg = Image.composite(bg, dark, vig)
bg.save(os.path.join(OUT, "bg.jpg"), quality=88)

# ---------------- 商品抠图 ----------------
def cutout(sku, h_target):
    src = Image.open(os.path.join(ROOT, "dataset", "products", sku + ".png")).convert("RGB")
    mask = Image.open(os.path.join(ROOT, "dataset", "products", sku + "_mask.png")).convert("L")
    if mask.size != src.size:
        mask = mask.resize(src.size, Image.LANCZOS)
    rgba = src.copy()
    rgba.putalpha(mask)
    bbox = rgba.getbbox()
    rgba = rgba.crop(bbox)
    w, h = rgba.size
    scale = h_target / h
    rgba = rgba.resize((max(1, int(w * scale)), h_target), Image.LANCZOS)
    return rgba

items = [
    ("SKU001", 340),   # 乐事薯片
    ("SKU003", 300),   # 奥利奥
    ("SKU004", 360),   # 蒙牛
    ("SKU008", 330),   # 可乐
]
meta = {}
for sku, hh in items:
    im = cutout(sku, hh)
    fn = sku + ".png"
    im.save(os.path.join(OUT, fn))
    meta[sku] = {"file": fn, "w": im.size[0], "h": im.size[1]}

with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("assets:", OUT)
for k, v in meta.items():
    print(k, v["w"], "x", v["h"])
