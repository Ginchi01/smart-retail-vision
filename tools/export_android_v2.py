# -*- coding: utf-8 -*-
"""导出 Android 端侧资产（v2：与电脑端 7552 维特征对齐）。

产物目录：android_assets_v2/
  yolo_product_nms.onnx    检测（输出 1x300x6），沿用现有
  densenet121_grid.onnx    特征主干，输入 1x3x384x384，输出 1x1024x12x12 特征图
  features.f32             特征库 Nx7552 float32 小端，行已 L2 归一化
  skus.json                id/name/price/pack 列表（取自 DB）
  rows.json                每行特征对应的 sku_id（与 DB 插入顺序一致）
  meta.json                维度与参数
"""
import json
import os
import shutil
import sqlite3

import numpy as np
import torch
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "android_assets_v2")
DB = os.path.join(ROOT, "app", "data", "smartmarket.db")
SRC_YOLO = os.path.join(ROOT, "android", "app", "src", "main", "assets", "yolo_product_nms.onnx")
os.makedirs(OUT, exist_ok=True)

INPUT_SIZE = 384
DIM_SEM = 7168          # 1024 全局 + 6×1024 网格
COLOR_WEIGHT = 0.45
PATCH_WEIGHT = 0.5
THRESHOLD = 0.65
MARGIN_MIN = 0.07


class DenseGrid(torch.nn.Module):
    """只输出主干特征图（1,1024,12,12），池化在端侧做，才能与电脑端逐位对齐。"""

    def __init__(self):
        super().__init__()
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = m.features.eval()

    def forward(self, x):
        return self.features(x)


def export_dense():
    dst = os.path.join(OUT, "densenet121_grid.onnx")
    net = DenseGrid().eval()
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(net, dummy, dst, opset_version=12,
                      input_names=["input"], output_names=["fmap"],
                      do_constant_folding=True, dynamic_axes=None, dynamo=False)
    for extra in (dst + ".data",):
        if os.path.exists(extra):
            os.remove(extra)
    print("[dense] ->", dst, round(os.path.getsize(dst) / 1e6, 1), "MB")


def export_yolo():
    dst = os.path.join(OUT, "yolo_product_nms.onnx")
    if os.path.exists(SRC_YOLO):
        shutil.copy(SRC_YOLO, dst)
        print("[yolo] copy ok", round(os.path.getsize(dst) / 1e6, 1), "MB")
    else:
        print("[yolo] 缺少源文件", SRC_YOLO)


def export_db():
    conn = sqlite3.connect(DB)
    rows = conn.execute("SELECT sku_id, vec, dim FROM feature ORDER BY id").fetchall()
    dims = {r[2] for r in rows}
    assert len(dims) == 1, dims
    dim = dims.pop()
    assert dim == DIM_SEM + 384, (dim, DIM_SEM + 384)
    mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]).astype(np.float32)
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
    mat.astype("<f4").tofile(os.path.join(OUT, "features.f32"))

    skus = []
    for sid, name, price, pack in conn.execute(
            "SELECT sku_id, name, price, pack FROM sku ORDER BY sku_id").fetchall():
        skus.append({"id": sid, "name": name, "price": float(price or 0), "pack": pack or ""})
    json.dump(skus, open(os.path.join(OUT, "skus.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump([r[0] for r in rows], open(os.path.join(OUT, "rows.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    json.dump({"dim": dim, "rows": len(rows), "sku_count": len(skus),
               "threshold": THRESHOLD, "margin_min": MARGIN_MIN,
               "topk": 5, "min_votes": 2, "color_weight": COLOR_WEIGHT,
               "patch_weight": PATCH_WEIGHT, "input_size": INPUT_SIZE,
               "crop_margin": 0.04, "yolo_conf": 0.30, "imgsz": 640},
              open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[db] features", mat.shape, "skus", len(skus))
    conn.close()


def verify():
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(OUT, "densenet121_grid.onnx"),
                               providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    print("[verify] fmap", y.shape)


if __name__ == "__main__":
    export_dense()
    export_yolo()
    export_db()
    verify()
