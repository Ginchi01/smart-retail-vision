"""训练商品检测 YOLOv8 模型，训练完把 best.pt 复制到 app/models/yolo_product.pt。

用法：
  python tools/train_yolo.py --epochs 40 --batch 16 --imgsz 640
  python tools/train_yolo.py --epochs 10 --model yolov8n.pt --name smoke   # 冒烟
"""
import argparse
import os
import shutil

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset", "yolo", "data.yaml")
APP_MODEL = os.path.join(ROOT, "app", "models", "yolo_product.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n/s/m 或已有权重路径")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="product_det")
    ap.add_argument("--workers", type=int, default=0, help="数据加载进程数；小内存机器用 0")
    ap.add_argument("--mosaic", type=float, default=0.5, help="马赛克增强概率")
    ap.add_argument("--no-copy", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=DATA,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        mosaic=args.mosaic,
        project=os.path.join(ROOT, "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
        val=True,
        patience=12,
        cache=False,
        amp=True,
    )

    best = os.path.join(ROOT, "runs", args.name, "weights", "best.pt")
    if os.path.exists(best) and not args.no_copy:
        os.makedirs(os.path.dirname(APP_MODEL), exist_ok=True)
        shutil.copyfile(best, APP_MODEL)
        print("[export] %s -> %s" % (best, APP_MODEL))

    metrics = model.val(data=DATA, imgsz=args.imgsz, batch=args.batch, device=args.device,
                        split="val", workers=0)
    print("[val] mAP50=%.4f mAP50-95=%.4f  precision=%.4f recall=%.4f"
          % (metrics.box.map50, metrics.box.map, metrics.box.mp, metrics.box.mr))


if __name__ == "__main__":
    main()
