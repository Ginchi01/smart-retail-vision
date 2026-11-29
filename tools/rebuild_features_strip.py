# -*- coding: utf-8 -*-
"""特征库升级：全局 1024 + 上/中/下三条带 3×1024 + 颜色直方图 384 = 4480 维。

原来的 1408 维（全局池化 + 颜色）会把"白纸盒 + 一列蓝字"平均成几乎同一个向量，
光明/华西/伊利/蒙牛之间分不开。这里改用同一次前向的 feature map 再做三条带池化，
品牌字、Logo、规格条码各占一条，区分度明显提升；同时清空旧特征、按注册图全量重建。
"""
import glob
import os
import sqlite3
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.pipeline import CheckoutPipeline  # noqa: E402

DB = os.path.join(ROOT, "app", "data", "smartmarket.db")
REG = os.path.join(ROOT, "dataset", "registration2")


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def main():
    # 1) 清空旧特征（维度不同，必须重建）
    c = sqlite3.connect(DB)
    n = c.execute("SELECT COUNT(*) FROM feature").fetchone()[0]
    c.execute("DELETE FROM feature")
    c.commit()
    c.close()
    print("清空旧特征 %d 条" % n)

    # 2) 重建
    pipe = CheckoutPipeline(os.path.join(ROOT, "app", "data"),
                            models_dir=os.path.join(ROOT, "app", "models"),
                            threshold=0.55, margin_min=0.06, detector="yolo",
                            yolo_weights=os.path.join(ROOT, "app", "models", "yolo_product.pt"))
    print("特征维度 =", pipe.db.dim or "待定")

    skus = [d for d in sorted(os.listdir(REG)) if os.path.isdir(os.path.join(REG, d))]
    for sku in skus:
        files = sorted(glob.glob(os.path.join(REG, sku, "*.png"))) + \
                sorted(glob.glob(os.path.join(REG, sku, "*.jpg")))
        imgs = [im for im in (imread_u(f) for f in files) if im is not None]
        if not imgs:
            print(sku, "无图，跳过")
            continue
        r = pipe.register(sku, imgs, source="strip")
        print("%s 注册 %d/%d 张，库内 %d 条" % (sku, r.get("added", 0), len(imgs), pipe.db.feature_count()))

    print("完成：%d 个 SKU，%d 条特征，维度 %d" % (
        len(pipe.db.list_sku()), pipe.db.feature_count(), pipe.db.dim))


if __name__ == "__main__":
    main()
