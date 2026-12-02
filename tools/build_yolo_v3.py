# -*- coding: utf-8 -*-
"""构建 v3 检测数据集：v2（白底+合成场景） + 真实桌面帧（标了桌上两件商品）
+ 真实场景负样本（显示器/键盘/墙面/杂物区域，教模型“这些不是商品”）。

产出 dataset/yolo_v3/{images,labels}/{train,val} 与 data_v3.yaml
"""
import glob
import os
import random
import shutil

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "dataset")
V2 = os.path.join(DS, "yolo_v2")
OUT = os.path.join(DS, "yolo_v3")
DESK = os.path.join(DS, "desk_real")

# 真实桌面帧里两件商品（1280x720 坐标）：华西牛奶 / 康师傅红烧牛肉面
DESK_BOXES = [(392, 300, 494, 560), (505, 425, 668, 568)]
MONITOR_CROP = (740, 0, 1280, 720)


def imread_u(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(p, im, q=92):
    ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        buf.tofile(p)


def write_label(path, boxes, w, h):
    with open(path, "w") as f:
        for x0, y0, x1, y1 in boxes:
            f.write("0 %.6f %.6f %.6f %.6f\n" % (
                (x0 + x1) / 2.0 / w, (y0 + y1) / 2.0 / h, (x1 - x0) * 1.0 / w, (y1 - y0) * 1.0 / h))


def ensure(split):
    os.makedirs(os.path.join(OUT, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels", split), exist_ok=True)


def copy_v2():
    n = 0
    for split in ("train", "val"):
        ensure(split)
        for img in glob.glob(os.path.join(V2, "images", split, "*.jpg")):
            name = os.path.basename(img)
            shutil.copy(img, os.path.join(OUT, "images", split, name))
            lab = os.path.join(V2, "labels", split, name[:-4] + ".txt")
            dst = os.path.join(OUT, "labels", split, name[:-4] + ".txt")
            if os.path.exists(lab):
                shutil.copy(lab, dst)
            else:
                open(dst, "w").close()
            n += 1
    print("[v2] 复制 %d 张" % n)


def add_desk():
    frames = sorted(glob.glob(os.path.join(DESK, "*.jpg")))
    n_tr = n_va = 0
    for i, f in enumerate(frames):
        im = imread_u(f)
        if im is None:
            continue
        h, w = im.shape[:2]
        split = "val" if i >= len(frames) - 1 else "train"   # 最后一帧留作验证
        name = "desk_%s_%02d.jpg" % (split, i)
        imwrite_u(os.path.join(OUT, "images", split, name), im)
        write_label(os.path.join(OUT, "labels", split, name[:-4] + ".txt"), DESK_BOXES, w, h)
        if split == "train":
            n_tr += 1
        else:
            n_va += 1
    print("[desk] 真实桌面 %d 训练 / %d 验证（每张标 2 件）" % (n_tr, n_va))


def overlap(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def add_negatives(rng, per_frame=14, crop_w=560, crop_h=420):
    """从真实桌面帧里裁“没有商品”的区域当负样本：显示器、键盘、墙面、货架杂物。"""
    frames = sorted(glob.glob(os.path.join(DESK, "*.jpg")))
    k = 0
    for f in frames:
        im = imread_u(f)
        if im is None:
            continue
        h, w = im.shape[:2]
        # 显示器区域：整块负样本，直接压掉“屏幕=商品”
        x0, y0, x1, y1 = MONITOR_CROP
        x1, y1 = min(x1, w), min(y1, h)
        crop = im[y0:y1, x0:x1]
        if crop.size:
            name = "neg_monitor_%03d.jpg" % k
            imwrite_u(os.path.join(OUT, "images", "train", name), crop)
            open(os.path.join(OUT, "labels", "train", name[:-4] + ".txt"), "w").close()
            k += 1
        # 随机无商品区域
        made = 0
        tries = 0
        while made < per_frame and tries < per_frame * 30:
            tries += 1
            cx = rng.randint(0, max(0, w - crop_w))
            cy = rng.randint(0, max(0, h - crop_h))
            box = (cx, cy, cx + crop_w, cy + crop_h)
            if any(overlap(box, b) for b in DESK_BOXES):
                continue
            crop = im[cy:cy + crop_h, cx:cx + crop_w]
            if crop.size == 0:
                continue
            name = "neg_desk_%03d.jpg" % k
            imwrite_u(os.path.join(OUT, "images", "train", name), crop)
            open(os.path.join(OUT, "labels", "train", name[:-4] + ".txt"), "w").close()
            k += 1
            made += 1
    print("[neg] 负样本 %d 张（显示器 %d 张 + 无商品区域）" % (k, len(frames)))


def copy_real():
    """真实手机特写照（v2 里单独放的 real_train/real_val），并进训练/验证。
    上一轮漏了这部分，模型就退化成了“框一大片”。"""
    n = 0
    for split, src in (("train", "real_train"), ("val", "real_val")):
        for img in glob.glob(os.path.join(V2, "images", src, "*.jpg")):
            name = "real_" + os.path.basename(img)
            shutil.copy(img, os.path.join(OUT, "images", split, name))
            lab = os.path.join(V2, "labels", src, os.path.basename(img)[:-4] + ".txt")
            dst = os.path.join(OUT, "labels", split, name[:-4] + ".txt")
            if os.path.exists(lab):
                shutil.copy(lab, dst)
            else:
                open(dst, "w").close()
            n += 1
    print("[real] 真实特写 %d 张" % n)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    ensure("train")
    ensure("val")
    rng = random.Random(20261202)
    copy_v2()
    copy_real()
    add_desk()
    add_negatives(rng)
    yaml = os.path.join(OUT, "data_v3.yaml")
    with open(yaml, "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: product\n"
                % OUT.replace("\\", "/"))
    tr = len(glob.glob(os.path.join(OUT, "images", "train", "*.jpg")))
    va = len(glob.glob(os.path.join(OUT, "images", "val", "*.jpg")))
    print("完成：train %d / val %d\n%s" % (tr, va, yaml))


if __name__ == "__main__":
    main()
