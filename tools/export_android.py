# -*- coding: utf-8 -*-
"""导出 Android 端侧资产：YOLOv8 ONNX(含NMS) + DenseNet121 特征 ONNX + 特征库 + SKU 元数据。

产物目录：android_assets/
  yolo_product_nms.onnx    检测（输出 1x300x6: x1,y1,x2,y2,score,cls）
  densenet121_feat.onnx    特征（输入 1x3x224x224，输出 1x1024，已 L2 归一化）
  features.f32             特征库 184x1408 float32 小端，行已 L2 归一化
  skus.json                id/name/price/pack 列表
  meta.json                dim / count / 参数
"""
import json
import os
import sqlite3
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "android_assets")
WEIGHTS = os.path.join(ROOT, "app", "models", "yolo_product.pt")
DB = os.path.join(ROOT, "app", "data", "smartmarket.db")
CATALOG = os.path.join(ROOT, "dataset", "catalog.json")
os.makedirs(OUT, exist_ok=True)


def export_yolo():
    from ultralytics import YOLO
    dst = os.path.join(OUT, "yolo_product_nms.onnx")
    if os.path.exists(dst):
        print("[yolo] 已存在，跳过", dst)
        return
    m = YOLO(WEIGHTS)
    p = m.export(format="onnx", imgsz=640, opset=12, nms=True, simplify=True,
                 dynamic=False, half=False, device="cpu")
    import shutil
    shutil.copy(p, dst)
    print("[yolo] ->", dst, os.path.getsize(dst) / 1e6, "MB")


class DenseFeat(torch.nn.Module):
    def __init__(self):
        super().__init__()
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = m.features

    def forward(self, x):
        f = self.features(x)
        f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        return F.normalize(f, dim=1)


def export_dense():
    dst = os.path.join(OUT, "densenet121_feat.onnx")
    if os.path.exists(dst):
        print("[dense] 已存在，跳过", dst)
        return
    net = DenseFeat().eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(net, dummy, dst, opset_version=12,
                      input_names=["input"], output_names=["feat"],
                      do_constant_folding=True, dynamic_axes=None)
    print("[dense] ->", dst, os.path.getsize(dst) / 1e6, "MB")


def export_db():
    conn = sqlite3.connect(DB)
    rows = conn.execute("SELECT sku_id, vec, dim FROM feature ORDER BY id").fetchall()
    dims = {r[2] for r in rows}
    assert len(dims) == 1, dims
    dim = dims.pop()
    mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]).astype(np.float32)
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
    mat.astype("<f4").tofile(os.path.join(OUT, "features.f32"))
    sku_ids = [r[0] for r in rows]

    catalog = json.load(open(CATALOG, encoding="utf-8"))
    items = catalog["items"] if isinstance(catalog, dict) else catalog
    meta = {it["sku_id"]: it for it in items}
    skus = []
    for sid in sorted(meta):
        it = meta[sid]
        skus.append({"id": sid, "name": it.get("name", sid), "price": float(it.get("price", 0)),
                     "pack": it.get("pack", ""), "dir": it.get("dir", "")})
    json.dump(skus, open(os.path.join(OUT, "skus.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(sku_ids, open(os.path.join(OUT, "rows.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"dim": dim, "rows": len(rows), "sku_count": len(skus),
               "threshold": 0.55, "topk": 5, "min_votes": 2,
               "color_weight": 0.75, "yolo_conf": 0.30, "yolo_iou": 0.55, "imgsz": 640},
              open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[db] features", mat.shape, "skus", len(skus))


def verify():
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(OUT, "densenet121_feat.onnx"), providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, 224, 224).astype(np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    print("[verify] dense out", y.shape, "norm", float(np.linalg.norm(y)))


if __name__ == "__main__":
    export_db()
    export_dense()
    export_yolo()
    verify()
