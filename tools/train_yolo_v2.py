# -*- coding: utf-8 -*-
"""在 v2 数据集（真实背景 + 实拍）上微调 YOLOv8 检测器。

以现有 app/models/yolo_product.pt 为起点，小学习率、低 batch（4GB 显存机器），
训练完把 best.pt 复制到 app/models/yolo_product_v2.pt，由评测脚本对比后再决定是否替换线上模型。
"""
import os

from ultralytics import YOLO

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
DATA = os.path.join(ROOT, "dataset", "yolo_v2", "data_v2.yaml")
BASE = os.path.join(ROOT, "app", "models", "yolo_product.pt")
DST = os.path.join(ROOT, "app", "models", "yolo_product_v2.pt")


def main():
    model = YOLO(BASE)
    res = model.train(
        data=DATA,
        epochs=24,
        imgsz=640,
        batch=4,
        workers=0,
        device=0,
        amp=True,
        project=os.path.join(ROOT, "runs"),
        name="product_v2",
        exist_ok=True,
        plots=False,
        cos_lr=True,
        lr0=0.002,
        lrf=0.02,
        warmup_epochs=2,
        mosaic=0.3,
        close_mosaic=6,
        copy_paste=0.0,
        degrees=6,
        translate=0.12,
        scale=0.45,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.02,
        hsv_s=0.55,
        hsv_v=0.4,
        patience=8,
        val=True,
        seed=20261127,
        verbose=True,
    )
    best = os.path.join(ROOT, "runs", "product_v2", "weights", "best.pt")
    if os.path.exists(best):
        import shutil
        shutil.copy(best, DST)
        print("saved:", DST)
    print("done", res.save_dir if res else "")


if __name__ == "__main__":
    main()
