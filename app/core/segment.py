# -*- coding: utf-8 -*-
"""
商品分割 / 目标检测（方案 A：经典 CV，零训练成本）

流程与 PPT 第 3 节一致：
  多商品图像 -> 背景估计 -> 前景差图 -> Otsu 自适应阈值 -> 形态学 -> 外轮廓 -> 候选框

特点：
- 适配"白板/纯净背景"拍摄（这套系统的标准采集环境），光影、投影、轻微渐变都能容忍
- 也支持一般背景：退化为 Otsu 全局分割 + 最大连通域约束
- 输出每个商品的 4 点最小外接矩形（供 align.py 做倾斜对齐）、掩膜、面积占比

可替换：若要上 YOLO 分割模型，只要保持 detect() 返回结构一致即可热插拔（见 tools/train_detector.md）。
"""
from dataclasses import dataclass, field
import os

import cv2
import numpy as np


@dataclass
class Detection:
    box: np.ndarray                  # (4,2) float32 最小外接矩形四点
    bbox: tuple                      # (x0,y0,x1,y1)
    score: float                     # 面积占比，作为可信度代理
    mask: np.ndarray = field(repr=False, default=None)


def _border_pixels(bgr, ring=8):
    h, w = bgr.shape[:2]
    r = max(2, min(ring, h // 8, w // 8))
    return np.concatenate([bgr[:r, :].reshape(-1, 3), bgr[-r:, :].reshape(-1, 3),
                           bgr[:, :r].reshape(-1, 3), bgr[:, -r:].reshape(-1, 3)])


def estimate_background(bgr):
    """用图像边框的中位色估计背景（白板/桌面），比假设纯白更稳。"""
    return np.median(_border_pixels(bgr), axis=0)


def foreground_map(bgr, bg=None):
    """逐像素与背景的最大通道差，归一化到 0~255。"""
    if bg is None:
        bg = estimate_background(bgr)
    d = np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    return np.clip(d * 2, 0, 255).astype(np.uint8), bg


def detect(bgr, min_area_ratio=0.004, max_items=12, bg_tol=18):
    """检测图中所有商品，返回按面积降序的 Detection 列表。"""
    h, w = bgr.shape[:2]
    fg, bg = foreground_map(bgr)
    fg = cv2.medianBlur(fg, 5)

    otsu_thr, _ = cv2.threshold(fg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(bg_tol, int(round(float(otsu_thr))))
    m = (fg >= thr).astype(np.uint8) * 255

    k = max(9, int(min(h, w) * 0.012) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8), iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * h * w
    area_img = h * w
    dets = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        rect = cv2.minAreaRect(c)
        (cx, cy), (rw, rh), ang = rect
        if rw < 12 or rh < 12:
            continue
        if a > 0.9 * area_img:      # 整图轮廓 = 背景没分干净
            continue
        box = cv2.boxPoints(rect).astype(np.float32)
        x0, y0, x1, y1 = _clip_bbox(box, w, h)
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [c], -1, 255, -1)
        dets.append(Detection(box=box, bbox=(x0, y0, x1, y1),
                              score=float(a / area_img), mask=mask))

    dets.sort(key=lambda d: -d.score)
    dets = dets[:max_items]

    merged = []
    for d in dets:
        keep = True
        for e in merged:
            if _iou(d.bbox, e.bbox) > 0.55:
                keep = False
                break
        if keep:
            merged.append(d)
    return merged


def _clip_bbox(box, w, h):
    x0, y0 = np.floor(box.min(axis=0)).astype(int)
    x1, y1 = np.ceil(box.max(axis=0)).astype(int)
    return max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)


def _refine_mask(fg, bbox, thr, orig_area):
    """在候选框内用更严格阈值重算轮廓，得到贴合商品的最小外接矩形。
    返回 (局部掩膜, 收紧后的 4 点框, 局部掩膜左上角 x, y)。"""
    x0, y0, x1, y1 = bbox
    x0, y0 = max(0, x0 - 2), max(0, y0 - 2)
    x1, y1 = min(fg.shape[1], x1 + 2), min(fg.shape[0], y1 + 2)
    roi = fg[y0:y1, x0:x1]
    hi = max(thr * 1.35, 60)
    mm = (roi >= hi).astype(np.uint8) * 255
    mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None, x0, y0
    big = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(big) < 0.45 * orig_area:
        return None, None, x0, y0
    rect = cv2.minAreaRect(big)
    box = cv2.boxPoints(rect).astype(np.float32)
    box[:, 0] += x0
    box[:, 1] += y0
    local = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(local, [big], -1, 255, -1)
    return local, box, x0, y0


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    return inter / float(area_a + area_b - inter)


def detect_one(bgr):
    """单商品图（注册用）：取最大目标；检测不到就把整张图当商品（留边）。"""
    dets = detect(bgr, min_area_ratio=0.02, max_items=3)
    if dets:
        return dets[0]
    h, w = bgr.shape[:2]
    pad_x, pad_y = int(w * 0.06), int(h * 0.06)
    box = np.array([[pad_x, pad_y], [w - pad_x, pad_y],
                    [w - pad_x, h - pad_y], [pad_x, h - pad_y]], np.float32)
    mask = np.zeros((h, w), np.uint8)
    mask[pad_y:h - pad_y, pad_x:w - pad_x] = 255
    return Detection(box=box, bbox=(pad_x, pad_y, w - pad_x, h - pad_y),
                     score=1.0, mask=mask)


# --------------------------------------------------------------------------
# YOLOv8 检测后端（方案 B：学习式检测，能拆开紧贴/轻微遮挡的商品）
# --------------------------------------------------------------------------
_YOLO = {"model": None, "device": None, "path": None}


def load_yolo(weights, device=None):
    """加载一次常驻内存；重复调用同一权重时直接复用。"""
    import torch
    from ultralytics import YOLO

    if _YOLO["model"] is not None and _YOLO["path"] == weights:
        return _YOLO["model"]
    dev = device if device is not None else (0 if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu")
    _YOLO["model"] = YOLO(weights)
    _YOLO["device"] = dev
    _YOLO["path"] = weights
    return _YOLO["model"]


def detect_yolo(bgr, weights=None, conf=0.30, iou=0.55, imgsz=640, max_items=15,
                min_area_ratio=0.0015):
    """YOLO 检测，返回结构与 detect() 完全一致，可直接替换使用。"""
    if weights is None:
        weights = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "models", "yolo_product.pt")
    model = load_yolo(weights)
    r = model.predict(bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False,
                      device=_YOLO["device"])[0]

    h, w = bgr.shape[:2]
    dets = []
    boxes = getattr(r, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return dets
    for i in range(len(boxes)):
        x0, y0, x1, y1 = [float(v) for v in boxes.xyxy[i].tolist()]
        sc = float(boxes.conf[i])
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w - 1, int(x1)), min(h - 1, int(y1))
        area = (x1 - x0) * (y1 - y0)
        if area < min_area_ratio * h * w or x1 - x0 < 10 or y1 - y0 < 10:
            continue
        box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        dets.append(Detection(box=box, bbox=(x0, y0, x1, y1),
                              score=sc, mask=None))
    dets.sort(key=lambda d: -d.score)
    return dets[:max_items]
