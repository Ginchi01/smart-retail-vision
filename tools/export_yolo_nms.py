"""从当前线上检测权重导出安卓端用的 ONNX（含 NMS，输出 1×300×6）。

背景：2026-11-30 发现 APK 里那份 `yolo_product_nms.onnx` 是早期权重，
同一张实拍图端侧出了 7 个错框、电脑端 v2 只出 1 个框命中——端侧和电脑端不是同一个检测器。
现在统一从 `app/models/yolo_product.pt`（= yolo_product_v2）导出。

用法：
    python tools/export_yolo_nms.py
产物：
    android/app/src/main/assets/yolo_product_nms.onnx
"""
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "app" / "models" / "yolo_product.pt"
DST = ROOT / "android" / "app" / "src" / "main" / "assets" / "yolo_product_nms.onnx"


def main():
    model = YOLO(str(SRC))
    out = Path(model.export(format="onnx", imgsz=640, opset=12, nms=True,
                            conf=0.30, iou=0.45, simplify=False))
    # ultralytics 会导出到 yolo_product.onnx，复制成安卓端读取的文件名
    shutil.copyfile(out, DST)
    print(f"exported -> {DST} ({DST.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
