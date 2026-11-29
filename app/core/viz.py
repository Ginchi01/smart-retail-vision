# -*- coding: utf-8 -*-
"""可视化：中文商品名标注（OpenCV 无法渲染中文，改用 PIL + 系统中文字体）"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


def _font(size):
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


GREEN = (60, 190, 110)
RED = (60, 70, 225)


def draw_items(bgr, items, font_size=None, show_price=True):
    """items: [{polygon, bbox, status, name, price, score, from_cache}]"""
    h, w = bgr.shape[:2]
    fs = font_size or max(14, int(min(h, w) / 46))
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    drw = ImageDraw.Draw(img)
    font = _font(fs)

    for it in items:
        ok = it.get("status") == "matched"
        rgb = GREEN if ok else RED
        poly = [(float(x), float(y)) for x, y in it["polygon"]]
        drw.line(poly + [poly[0]], fill=rgb, width=max(2, fs // 10))

        label = it.get("name") if ok else "未注册"
        if ok and show_price:
            label += "  ¥%.2f" % float(it.get("price") or 0)
        if it.get("from_cache"):
            label += " [cache]"

        tb = drw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        x0, y0 = int(it["bbox"][0]), int(it["bbox"][1])
        tx = max(2, min(w - tw - 6, x0))
        ty = y0 - th - 8 if y0 - th - 8 > 2 else y0 + 4
        drw.rectangle([tx - 3, ty - 3, tx + tw + 3, ty + th + 3], fill=rgb)
        drw.text((tx, ty), label, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
