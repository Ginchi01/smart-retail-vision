# -*- coding: utf-8 -*-
"""在 v3 数据集上微调检测器（真实桌面 + 负样本），产出 yolo_product_v3.pt。"""
import os
import shutil

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset", "yolo_v3", "data_v3.yaml")
BASE = os.path.join(ROOT, "app", "models", "yolo_product_v2_old_20261202.pt")
DST = os.path.join(ROOT, "app", "models", "yolo_product_v3b.pt")


def main():
    model = YOLO(BASE)
    res = model.train(
        data=DATA,
        epochs=30,
        imgsz=640,
        batch=4,
        workers=0,
        device=0,
        amp=True,
        project=os.path.join(ROOT, "runs"),
        name="product_v3",
        exist_ok=True,
        plots=False,
        cos_lr=True,
        lr0=0.0015,
        lrf=0.02,
        warmup_epochs=2,
        mosaic=0.25,
        close_mosaic=5,
        degrees=6,
        translate=0.12,
        scale=0.45,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.02,
        hsv_s=0.55,
        hsv_v=0.4,
        patience=10,
        val=True,
        seed=20261202,
        verbose=True,
    )
    best = os.path.join(ROOT, "runs", "product_v3", "weights", "best.pt")
    if os.path.exists(best):
        shutil.copy(best, DST)
        print("saved:", DST)
    print("done", getattr(res, "save_dir", ""))


if __name__ == "__main__":
    main()
