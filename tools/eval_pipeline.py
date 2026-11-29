# -*- coding: utf-8 -*-
"""
离线评估：在测试场景集上跑识别，给出准确率 / 串货 / 未知 / 漏检，并输出可视化到
dataset/_eval_vis/。这是答辩时"量化指标"的来源。

用法（项目根目录）：
    python tools/eval_pipeline.py --detector yolo --threshold 0.55 \
        --test-dir dataset/yolo/images/test --meta dataset/yolo/meta.json --save-vis
    python tools/eval_pipeline.py --detector cv --threshold 0.72   # 对比经典分割
    python tools/eval_pipeline.py --reuse --threshold 0.60          # 复用已注册特征库，只换阈值
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from core.align import upright_crop
from core.db import FeatureDB
from core.imgio import imread_u, imwrite_u
from core.pipeline import CheckoutPipeline
from core.segment import detect, detect_yolo, _iou


def build_pipeline(arch, threshold, data_dir, models_dir, reset, detector="cv", yolo_weights=None):
    if reset:
        db_file = os.path.join(data_dir, "smartmarket.db")
        for suf in ("", "-wal", "-shm"):
            f = db_file + suf
            if os.path.exists(f):
                os.remove(f)
    return CheckoutPipeline(data_dir, models_dir=models_dir, arch=arch, threshold=threshold,
                            detector=detector, yolo_weights=yolo_weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="densenet121")
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--reuse", action="store_true", help="复用已有特征库")
    ap.add_argument("--detector", default="yolo", choices=["cv", "yolo"], help="检测后端")
    ap.add_argument("--yolo-weights", default=None)
    ap.add_argument("--split", default="test", help="未指定 --test-dir 时的子目录名")
    ap.add_argument("--test-dir", default=None, help="图片目录，默认 dataset/<split>")
    ap.add_argument("--meta", default=None, help="标注 meta.json，默认 <test-dir>/labels.json")
    ap.add_argument("--catalog", default=None, help="商品档案，默认 dataset/catalog.json")
    ap.add_argument("--reg-dir", default=None, help="注册图目录，默认 dataset/registration2")
    ap.add_argument("--save-vis", action="store_true")
    ap.add_argument("--color-weight", type=float, default=None,
                    help="颜色直方图权重，默认跟随 FeatureExtractor（当前 0.45）")
    ap.add_argument("--patch-weight", type=float, default=None,
                    help="2×3 网格局部特征权重，默认跟随 FeatureExtractor（当前 0.5）")
    ap.add_argument("--input-size", type=int, default=None,
                    help="主干输入边长，默认跟随 FeatureExtractor（当前 384）")
    ap.add_argument("--margin-min", type=float, default=0.07,
                    help="top1 领先 top2 的最小幅度，0 表示关闭")
    ap.add_argument("--margin-high-score", type=float, default=1.0,
                    help="高分放行门槛（默认 1.0 即关闭）")
    ap.add_argument("--margin-high", type=float, default=0.0,
                    help="分数≥margin-high-score 时所需的最小领先幅度")
    ap.add_argument("--db-dir", default=None,
                    help="特征库目录，默认 dataset/eval_db；配合 --reuse 可直评生产库 app/data")
    ap.add_argument("--no-tta", action="store_true", help="关闭翻转 TTA")
    args = ap.parse_args()

    data_dir = os.path.abspath(args.db_dir or os.path.join(ROOT, "dataset", "eval_db"))
    if not args.reuse and os.sep + "app" + os.sep + "data" in data_dir + os.sep:
        raise SystemExit("拒绝在 --db-dir 指向 app/data 时重建特征库（会删掉生产库）")
    models = os.path.join(ROOT, "app", "models")
    p = build_pipeline(args.arch, args.threshold, data_dir, models, reset=not args.reuse,
                       detector=args.detector, yolo_weights=args.yolo_weights)
    p.margin_min = args.margin_min
    if args.color_weight is not None:
        p.ext.color_weight = args.color_weight
    if args.patch_weight is not None:
        p.ext.patch_weight = args.patch_weight
    if args.input_size is not None:
        p.ext.input_size = args.input_size
    p.ext.tta = not args.no_tta
    if not args.reuse:
        catalog = args.catalog or os.path.join(ROOT, "dataset", "catalog.json")
        reg = args.reg_dir or os.path.join(ROOT, "dataset", "registration2")
        info = p.seed_demo(catalog, reg)
        print("[注册] %s" % info)

    test_dir = args.test_dir or os.path.join(ROOT, "dataset", args.split)
    meta_path = args.meta or os.path.join(test_dir, "labels.json")
    if not args.test_dir:
        print("[提示] 未指定 --test-dir，默认使用 %s" % os.path.relpath(test_dir, ROOT))
        print("       若要复现 README 的 463 件口径，请传入 "
              "--test-dir dataset\\yolo\\images\\test --meta dataset\\yolo\\meta.json")
        print("       （小样本口径与大样本不可直接比较，别拿两者的百分比互相对照）")
    raw = json.load(open(meta_path, encoding="utf-8"))
    if isinstance(raw, dict):                      # yolo meta.json: {file: [{sku_id,bbox}]}
        in_dir = set(os.listdir(test_dir)) if os.path.isdir(test_dir) else set()
        cases = [{"file": k, "items": [{"sku": it["sku_id"], "box": it["bbox"]} for it in v]}
                 for k, v in raw.items() if not in_dir or k in in_dir]
    else:
        cases = raw
    vis_dir = os.path.join(ROOT, "dataset", "_eval_vis", os.path.basename(test_dir.rstrip("\\/")))
    os.makedirs(vis_dir, exist_ok=True)

    tp = wrong = unknown = miss = 0
    gt_total = 0
    pred_total = 0
    per_sku = {}

    def stat(sku, key):
        d = per_sku.setdefault(sku, {"tp": 0, "wrong": 0, "unknown": 0, "miss": 0})
        d[key] += 1

    for lf in cases:
        img = imread_u(os.path.join(test_dir, lf["file"]))
        dets = detect_yolo(img, weights=args.yolo_weights) if args.detector == "yolo" else detect(img)
        patches = [upright_crop(img, d.box) for d in dets]
        keep = [(d, pt) for d, pt in zip(dets, patches) if pt is not None]
        feats = p.ext.extract([pt for _, pt in keep]) if keep else np.zeros((0, 1))
        preds = [(d.bbox, p.db.match(f, threshold=args.threshold, margin_min=args.margin_min,
                                     margin_high_score=args.margin_high_score,
                                     margin_high=args.margin_high))
                 for (d, _), f in zip(keep, feats)]
        pred_total += len(preds)

        gt_total += len(lf["items"])
        for g in lf["items"]:
            best, best_iou = None, 0.0
            for bbox, m in preds:
                v = _iou(g["box"], list(bbox))
                if v > best_iou:
                    best, best_iou = m, v
            if best is None or best_iou < 0.35:
                miss += 1
                stat(g["sku"], "miss")
            elif best["status"] != "matched":
                unknown += 1
                stat(g["sku"], "unknown")
            elif best["sku_id"] == g["sku"]:
                tp += 1
                stat(g["sku"], "tp")
            else:
                wrong += 1
                stat(g["sku"], "wrong")

        if args.save_vis:
            from core.viz import draw_items
            vis_items = []
            for bbox, m in preds:
                ok = m["status"] == "matched"
                vis_items.append({"polygon": [[bbox[0], bbox[1]], [bbox[2], bbox[1]],
                                              [bbox[2], bbox[3]], [bbox[0], bbox[3]]],
                                  "bbox": bbox, "status": m["status"],
                                  "name": m.get("name"), "price": m.get("price"),
                                  "score": m.get("score")})
            vis = draw_items(img, vis_items)
            for g in lf["items"]:
                cv2.rectangle(vis, (g["box"][0], g["box"][1]), (g["box"][2], g["box"][3]),
                              (200, 120, 40), 1)
            imwrite_u(os.path.join(vis_dir, lf["file"]), vis)

    acc = tp / max(1, gt_total)
    print("\n==== 评估（arch=%s threshold=%.2f detector=%s test=%s）===="
          % (args.arch, args.threshold, args.detector, os.path.basename(test_dir.rstrip("\\/"))))
    print("GT 商品数      : %d" % gt_total)
    print("预测框数       : %d" % pred_total)
    print("识别正确       : %d" % tp)
    print("串货(错类)     : %d" % wrong)
    print("拒绝识别(未知) : %d" % unknown)
    print("漏检           : %d" % miss)
    print("单品准确率     : %.1f%%" % (100 * acc))
    print("分 SKU         : %s" % json.dumps(per_sku, ensure_ascii=False))
    if args.save_vis:
        print("可视化         : %s" % vis_dir)


if __name__ == "__main__":
    main()
