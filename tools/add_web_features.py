# -*- coding: utf-8 -*-
"""把采集到的同款真实商品图注册进对应 SKU，补足"一张实拍打天下"的样本缺陷。

只收单件、白底/干净背景、确实是同款的图；整箱、多盒、带场景道具的一律不收，
避免把包装箱或场景当成商品特征。
"""
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
sys.path.insert(0, os.path.join(ROOT, "app"))
from core.pipeline import CheckoutPipeline  # noqa: E402

WEB = os.path.join(ROOT, "dataset", "web_products")

PLAN = {
    "SKU027": ["光明新鲜牧场950.jpg", "光明新鲜牧场950_斜置.jpg",
               "光明新鲜牧场950_立体.jpg", "光明新鲜牧场950_背面.jpg",
               "光明新鲜牧场950_单盒.jpg"],
}


def imread_u(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def main():
    pipe = CheckoutPipeline(os.path.join(ROOT, "app", "data"),
                            models_dir=os.path.join(ROOT, "app", "models"),
                            threshold=0.70, margin_min=0.05, detector="yolo",
                            yolo_weights=os.path.join(ROOT, "app", "models", "yolo_product.pt"))
    print("当前 %d 个 SKU，%d 条特征，维度 %s" % (
        len(pipe.db.list_sku()), pipe.db.feature_count(), pipe.db.dim))
    for sku, files in PLAN.items():
        imgs = []
        for f in files:
            p = os.path.join(WEB, f)
            im = imread_u(p) if os.path.exists(p) else None
            if im is not None:
                imgs.append(im)
        r = pipe.register(sku, imgs, source="web")
        print("%s 追加 %d 条（来源 %d 张），库内共 %d 条" % (
            sku, r.get("added", 0), len(imgs), pipe.db.feature_count()))
    print("完成：%d 条特征" % pipe.db.feature_count())


if __name__ == "__main__":
    main()
