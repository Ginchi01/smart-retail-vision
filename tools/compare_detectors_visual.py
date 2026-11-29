# -*- coding: utf-8 -*-
"""生成“旧检测器 vs 新检测器”在 4 张手机实拍上的可视对比图（中文标题用 PIL 字体）。"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
OUT = os.path.join(ROOT, "docs", "screenshots", "检测器对比_旧vs新.png")
PHOTOS = ["光明鲜牛奶.jpg", "新希望牛奶.jpg", "相印手帕纸.jpg", "维达抽纸.jpg"]
SHORT = {"光明鲜牛奶.jpg": "光明", "新希望牛奶.jpg": "新希望",
         "相印手帕纸.jpg": "相印", "维达抽纸.jpg": "维达"}
FONT = "C:/Windows/Fonts/msyh.ttc"
BAR = 30


def load(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def draw(img, dets, color):
    im = img.copy()
    for x0, y0, x1, y1, c in dets:
        cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), color, 3)
        cv2.putText(im, "%.2f" % c, (int(x0) + 4, max(14, int(y0) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return im


def main():
    from ultralytics import YOLO
    old = YOLO(os.path.join(ROOT, "app", "models", "yolo_product_v1_20261126.pt"))
    new = YOLO(os.path.join(ROOT, "app", "models", "yolo_product.pt"))

    tiles, texts = [], []
    for k, model in enumerate((old, new)):
        row = []
        for name in PHOTOS:
            img = load(os.path.join(ROOT, "docs", "real_products", name))
            r = model.predict(img, conf=0.30, iou=0.55, imgsz=640, verbose=False)[0]
            dets = [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c))
                    for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())] if r.boxes is not None else []
            vis = draw(img, dets, (50, 50, 225) if k == 0 else (40, 165, 55))
            h = 260
            vis = cv2.resize(vis, (max(1, int(vis.shape[1] * h / vis.shape[0])), h))
            tile = np.vstack([np.zeros((BAR, vis.shape[1], 3), np.uint8), vis])
            tile = cv2.copyMakeBorder(tile, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            row.append(tile)
            texts.append((("旧" if k == 0 else "新") + "·" + SHORT[name],
                          len(dets), k))
        tiles.append(row)

    sheet = np.vstack([np.hstack(tiles[0]), np.hstack(tiles[1])])
    ys = [0, tiles[0][0].shape[0]]
    im = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 14)
    x = 0
    for i, (label, n, k) in enumerate(texts):
        if i == 4:
            x = 0
        w = tiles[k][i % 4].shape[1]
        txt = "%s  %d框" % (label, n)
        dr.text((x + 6, ys[k] + 8), txt, font=font, fill=(255, 255, 255))
        x += w
    im.save(OUT)
    print("saved", OUT, im.size)


if __name__ == "__main__":
    main()
