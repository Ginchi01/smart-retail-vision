# -*- coding: utf-8 -*-
"""全流程编排：注册 / 识别 / 结算（对应 PPT 第 1、5、6 节）"""
import os
import time
import uuid

import cv2
import numpy as np

from .align import upright_crop
from .db import FeatureDB, TrackCache
from .feature import get_extractor
from .segment import detect, detect_one, detect_yolo

GREEN = (80, 200, 120)
RED = (70, 80, 230)
BLUE = (230, 140, 60)


class CheckoutPipeline:
    def __init__(self, data_dir, models_dir=None, arch="densenet121", threshold=0.62,
                 detector="cv", yolo_weights=None, yolo_conf=0.30, margin_min=0.03):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.db = FeatureDB(os.path.join(data_dir, "smartmarket.db"))
        self.ext = get_extractor(arch, torch_home=models_dir)
        self.threshold = threshold
        self.margin_min = margin_min      # top1 必须领先 top2 的幅度，否则判 unknown
        self.detector = detector              # "cv" 经典分割 / "yolo" 学习式检测
        self.yolo_weights = yolo_weights
        self.yolo_conf = yolo_conf
        self.track_cache = TrackCache(ttl=2.0)
        self.cover_dir = os.path.join(data_dir, "covers")
        os.makedirs(self.cover_dir, exist_ok=True)

    def _detect(self, bgr):
        if self.detector == "yolo":
            return detect_yolo(bgr, weights=self.yolo_weights, conf=self.yolo_conf)
        return detect(bgr)

    # ---------------- 注册 ----------------
    def register(self, sku_id, images, source="manual"):
        """images: list[ndarray]。一图一条特征，建议多角度 5~10 张。"""
        crops = []
        for bgr in images:
            det = detect_one(bgr)
            # 注册和线上用同一个检测器，否则框的范围不一致，特征也会漂
            if self.detector == "yolo":
                try:
                    dets = self._detect(bgr)
                except Exception:
                    dets = []
                if dets:
                    det = max(dets, key=lambda d: d.score)
            patch = upright_crop(bgr, det.box)
            if patch is not None:
                crops.append(patch)
        if not crops:
            return {"ok": False, "msg": "没有可用图像", "added": 0}
        feats = self.ext.extract(crops)
        stat = {"added": 0, "duplicate": 0, "replaced": 0, "conflict": 0}
        conflicts = []
        for f in feats:
            r = self.db.add_feature(sku_id, f, source=source)
            st = r.get("status", "added")
            stat[st] = stat.get(st, 0) + 1
            if st == "conflict":
                conflicts.append(r.get("conflict_sku", "?"))
        # 首张作为封面，并回写 SKU 表（否则前端列表没有缩略图）
        cover = os.path.join(self.cover_dir, sku_id + ".jpg")
        cover_url = "/data/covers/" + sku_id + ".jpg"
        if not os.path.exists(cover):
            from .imgio import imwrite_u
            imwrite_u(cover, crops[0])
        meta = self.db.get_sku(sku_id)
        if meta:
            self.db.upsert_sku(sku_id, meta["name"], meta["price"], meta.get("pack", ""),
                               meta.get("barcode", ""), cover_url)
        return {"ok": True, "added": stat["added"] + stat["replaced"], "cover": cover_url,
                "stat": stat, "conflict_skus": sorted(set(conflicts)),
                "per_sku": self.db.count_feature_of(sku_id)}

    # ---------------- 识别 ----------------
    def recognize(self, bgr, annotate=True, track_id=None, use_cache=True):
        t0 = time.time()
        dets = self._detect(bgr)
        items, crops = [], []
        for d in dets:
            patch = upright_crop(bgr, d.box)
            if patch is None:
                continue
            crops.append((d, patch))

        results = []
        if crops:
            feats = self.ext.extract([p for _, p in crops])
            for (d, patch), f in zip(crops, feats):
                cached = self.track_cache.get(track_id, None) if (use_cache and track_id) else None
                if cached is not None:
                    m = dict(cached)
                    m["from_cache"] = True
                else:
                    m = self.db.match(f, threshold=self.threshold, margin_min=self.margin_min)
                    if use_cache and track_id:
                        self.track_cache.put(track_id, d.bbox, m)
                items.append({
                    "bbox": [int(v) for v in d.bbox],
                    "polygon": [[float(x), float(y)] for x, y in d.box],
                    "area_ratio": round(d.score, 4),
                    **{k: m.get(k) for k in ("status", "sku_id", "name", "price", "score",
                                              "margin", "votes")},
                    "from_cache": m.get("from_cache", False),
                    "candidates": m.get("candidates", []),
                })

        items = self._dedupe(items)

        if annotate:
            vis = self.annotate(bgr, items)
        else:
            vis = None
        elapsed = round(time.time() - t0, 3)
        return {"items": items, "elapsed": elapsed, "image": vis, "count": len(items)}

    # ---------------- 去重 ----------------
    @staticmethod
    def _dedupe(items, iou_max=0.25, contain_max=0.80):
        """两个框若高度重叠（IoU≥0.25）或一个几乎包住另一个，视为同一件商品，
        只留“已识别优先、分数高优先”的那个：既避免一件被切成两框重复计价，
        也避免同一件货上同时挂着 matched 框和 unknown 框。"""
        def area(b):
            return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

        def inter(a, b):
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            return max(0, x2 - x1) * max(0, y2 - y1)

        def rank(it):
            return (1 if it.get("status") == "matched" else 0, it.get("score") or 0)

        keep = []
        for it in sorted(items, key=rank, reverse=True):
            dup = False
            for k in keep:
                ia = inter(it["bbox"], k["bbox"])
                if ia <= 0:
                    continue
                iou = ia / max(1e-6, area(it["bbox"]) + area(k["bbox"]) - ia)
                if iou >= iou_max or ia / max(1e-6, min(area(it["bbox"]), area(k["bbox"]))) >= contain_max:
                    dup = True
                    break
            if not dup:
                keep.append(it)
        return keep

    @staticmethod
    def annotate(bgr, items):
        from .viz import draw_items
        return draw_items(bgr, items)

    # ---------------- 结算 ----------------
    def checkout(self, items):
        """items: [{sku_id,name,price,qty}]；按数量×价格汇总，落订单。"""
        clean, total = [], 0.0
        for it in items:
            qty = max(1, int(it.get("qty", 1)))
            price = float(it.get("price", 0) or 0)
            subtotal = round(price * qty, 2)
            total += subtotal
            clean.append({"sku_id": it.get("sku_id"), "name": it.get("name"),
                          "price": price, "qty": qty, "subtotal": subtotal})
        total = round(total, 2)
        order_id = time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:4]
        self.db.save_order(order_id, total, {"items": clean})
        return {"order_id": order_id, "items": clean, "total": total,
                "created_at": time.time()}

    # ---------------- 工具 ----------------
    def seed_demo(self, sku_meta_path, reg_dir):
        """把演示数据集注册进库（也可用于你自己的视频抽帧目录）。"""
        import json
        with open(sku_meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        from .imgio import imread_u
        added = 0
        for s in meta:
            sid = s.get("sku") or s.get("sku_id")
            self.db.upsert_sku(sid, s["name"], s["price"], s.get("pack", ""))
            d = os.path.join(reg_dir, sid)
            imgs = []
            if os.path.isdir(d):
                for fn in sorted(os.listdir(d)):
                    if fn.lower().endswith((".jpg", ".png", ".jpeg")):
                        im = imread_u(os.path.join(d, fn))
                        if im is not None:
                            imgs.append(im)
            if imgs:
                r = self.register(sid, imgs, source="seed")
                added += r["added"]
        return {"skus": len(meta), "features": added}



