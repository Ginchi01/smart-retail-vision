# -*- coding: utf-8 -*-
"""
构建"按包装类别"的分类数据集（PPT 4.1：袋装/盒装/瓶装/罐装 4 个模型）

输入：
    dataset/registration/{sku_id}/*.png      -> 训练集
    dataset/scenes/*.png + labels.json       -> 验证集（从场景里按标注框裁剪，更接近真实拍摄）
    dataset/sku_meta.json                    -> sku_id -> 包装类别

输出：
    dataset/cls/train/<包装>/<sku>/*.jpg
    dataset/cls/val/<包装>/<sku>/*.jpg

用法：python tools/build_cls_dataset.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop
from core.imgio import imread_u, imwrite_u


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imwrite_u(path, img)


def main():
    meta = json.load(open(os.path.join(ROOT, "dataset", "sku_meta.json"), encoding="utf-8"))
    sku2pack = {m["sku"]: m["pack"] for m in meta}
    out = os.path.join(ROOT, "dataset", "cls")
    n = {"train": 0, "val": 0}

    # ---- 训练集：注册图（多角度）
    reg_root = os.path.join(ROOT, "dataset", "registration")
    for sku in sorted(os.listdir(reg_root)):
        d = os.path.join(reg_root, sku)
        if not os.path.isdir(d) or sku not in sku2pack:
            continue
        pack = sku2pack[sku]
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            img = imread_u(os.path.join(d, fn))
            if img is None:
                continue
            save(img, os.path.join(out, "train", pack, sku, fn))
            n["train"] += 1

    # ---- 验证集：测试场景里的商品裁剪
    scn = os.path.join(ROOT, "dataset", "test")
    labels = json.load(open(os.path.join(scn, "labels.json"), encoding="utf-8"))
    for lf in labels:
        img = imread_u(os.path.join(scn, lf["file"]))
        for i, it in enumerate(lf["items"]):
            box = np.array(it["box"], np.float32)
            patch = upright_crop(img, np.array([[box[0], box[1]], [box[2], box[1]],
                                                [box[2], box[3]], [box[0], box[3]]], np.float32))
            if patch is None:
                continue
            pack = sku2pack.get(it["sku"], "")
            name = "%s_%02d.jpg" % (os.path.splitext(lf["file"])[0], i)
            save(patch, os.path.join(out, "val", pack, it["sku"], name))
            n["val"] += 1

    print("[dataset] train=%d val=%d -> %s" % (n["train"], n["val"], out))
    for split in ("train", "val"):
        for pack in sorted(os.listdir(os.path.join(out, split))):
            d = os.path.join(out, split, pack)
            if os.path.isdir(d):
                cnt = sum(len(os.listdir(os.path.join(d, s))) for s in os.listdir(d))
                print("   %-5s %-4s %d 张 / %d 类" % (split, pack, cnt, len(os.listdir(d))))


if __name__ == "__main__":
    main()
