# -*- coding: utf-8 -*-
"""
准备演示数据集（无需真人拍摄即可跑通全流程）

输入：dataset/raw/*.png   电商白底商品图
输出：
  dataset/products/{sku}.png        紧贴商品的白底裁切图
  dataset/products/{sku}_mask.png   商品剪影（255=商品）
  dataset/registration/{sku}/*.png  多角度注册图（模拟 5 号/PPT 的注册视频抽帧）
  dataset/scenes/*.png + labels.json  多商品场景图（白板拍摄 + 投影）
  dataset/test/*.png  + labels.json   测试场景图（不同随机种子，用于评估）
  dataset/sku_meta.json              SKU 元信息（名称/价格/包装类别）

用法：python tools/prepare_demo_dataset.py
"""
import json
import os
import random

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "dataset", "raw")
PROD = os.path.join(ROOT, "dataset", "products")
REG = os.path.join(ROOT, "dataset", "registration")
SCN = os.path.join(ROOT, "dataset", "scenes")
TEST = os.path.join(ROOT, "dataset", "test")

SKUS = [
    {"sku": "SKU001", "file": "lays.png",      "name": "乐事薯片(原味)",  "price": 6.5,  "pack": "袋装"},
    {"sku": "SKU002", "file": "ksf_noodle.png", "name": "康师傅红烧牛肉面", "price": 4.5,  "pack": "袋装"},
    {"sku": "SKU003", "file": "oreo.png",      "name": "奥利奥夹心饼干",  "price": 12.9, "pack": "盒装"},
    {"sku": "SKU004", "file": "mengniu.png",   "name": "蒙牛纯牛奶1L",    "price": 11.8, "pack": "盒装"},
    {"sku": "SKU005", "file": "cestbon.png",   "name": "怡宝纯净水555ml", "price": 2.0,  "pack": "瓶装"},
    {"sku": "SKU006", "file": "nongfu.png",    "name": "农夫山泉550ml",   "price": 2.0,  "pack": "瓶装"},
    {"sku": "SKU007", "file": "wanglaoji.png", "name": "王老吉310ml",     "price": 3.5,  "pack": "罐装"},
    {"sku": "SKU008", "file": "cocacola.png",  "name": "可口可乐330ml",   "price": 3.0,  "pack": "罐装"},
]


def imread_u(path, flag=cv2.IMREAD_COLOR):
    """兼容中文路径的读图。"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)


def imwrite_u(path, img):
    """兼容中文路径的写图。"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError("encode fail " + path)
    buf.tofile(path)


def extract_silhouette(bgr: np.ndarray) -> np.ndarray:
    """从商品图提取剪影。

    做法：先用图像四周边框的中位色估计"桌面/背景色"，再对逐像素色差做 Otsu 二值化，
    与饱和度图取并集，闭运算后用最大外轮廓填实，最后轻微腐蚀去掉白底光晕。
    这样即便素材是浅灰渐变背景也能稳定抠出商品。
    """
    border = np.concatenate([bgr[0, :], bgr[-1, :], bgr[:, 0], bgr[:, -1]]).astype(np.int16)
    bg = np.median(border, axis=0)

    d = np.abs(bgr.astype(np.int16) - bg).max(axis=2)
    d8 = np.clip(d * 3, 0, 255).astype(np.uint8)
    _, m1 = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m2 = (hsv[:, :, 1] > 45).astype(np.uint8) * 255          # 彩色印刷区域（浅色瓶身兜底）
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)                          # 白瓶身/白纸盒的轮廓线
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    m = cv2.bitwise_or(cv2.bitwise_or(m1, m2), edges)

    k = max(9, int(min(bgr.shape[:2]) * 0.02) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8), iterations=3)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros_like(m)
    big = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(big) < 0.02 * bgr.shape[0] * bgr.shape[1]:
        return np.zeros_like(m)
    solid = np.zeros_like(m)
    cv2.drawContours(solid, [big], -1, 255, -1)               # 整个外轮廓填实，白瓶身不镂空

    # 兜底：轮廓几乎铺满整张图（说明背景没分离干净）时，用彩色区域+边缘的凸包重新约束
    bbox_area = cv2.boundingRect(big)[2] * cv2.boundingRect(big)[3]
    if cv2.contourArea(big) > 0.92 * bbox_area:
        pts = cv2.findNonZero(cv2.bitwise_or(m2, edges))
        if pts is not None:
            hull = cv2.convexHull(pts)
            solid = np.zeros_like(m)
            cv2.drawContours(solid, [hull], -1, 255, -1)

    solid = cv2.erode(solid, np.ones((3, 3), np.uint8))
    return solid


def build_products():
    meta = []
    os.makedirs(PROD, exist_ok=True)
    for s in SKUS:
        p = os.path.join(RAW, s["file"])
        bgr = imread_u(p)
        if bgr is None:
            raise RuntimeError("read fail " + p)
        # 统一到白底（部分素材带浅灰/浅蓝底）
        if bgr.shape[0] < 400:
            scale = 400 / bgr.shape[0]
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        mask = extract_silhouette(bgr)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            raise RuntimeError("mask empty " + s["sku"])
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        pad = 6
        y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
        y1 = min(bgr.shape[0] - 1, y1 + pad)
        x1 = min(bgr.shape[1] - 1, x1 + pad)
        crop = bgr[y0:y1 + 1, x0:x1 + 1]
        cmask = mask[y0:y1 + 1, x0:x1 + 1]
        imwrite_u(os.path.join(PROD, s["sku"] + ".png"), crop)
        imwrite_u(os.path.join(PROD, s["sku"] + "_mask.png"), cmask)
        meta.append({**s, "w": int(crop.shape[1]), "h": int(crop.shape[0])})
        print(f"[product] {s['sku']} {s['name']} {crop.shape[1]}x{crop.shape[0]}")
        # 素材自带水印/文字说明的，裁掉干扰：仅保留剪影内
    with open(os.path.join(PROD, "products_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def load_product(sku):
    bgr = imread_u(os.path.join(PROD, sku + ".png"), cv2.IMREAD_COLOR)
    mask = imread_u(os.path.join(PROD, sku + "_mask.png"), cv2.IMREAD_GRAYSCALE)
    return bgr, mask


def paste(scene, crop, cmask, center, angle, target_h, shadow=True):
    """把商品按角度/尺度贴到白底场景上，并画投影。"""
    h, w = crop.shape[:2]
    scale = target_h / h
    nw, nh = max(8, int(w * scale)), max(8, int(target_h))
    crop_r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(cmask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    diag = int(np.ceil(np.hypot(nw, nh))) + 4
    canvas = np.full((diag, diag, 3), 255, np.uint8)
    mcanvas = np.zeros((diag, diag), np.uint8)
    ox, oy = (diag - nw) // 2, (diag - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = crop_r
    mcanvas[oy:oy + nh, ox:ox + nw] = mask_r

    M = cv2.getRotationMatrix2D((diag / 2, diag / 2), angle, 1.0)
    canvas = cv2.warpAffine(canvas, M, (diag, diag), borderValue=(255, 255, 255))
    mcanvas = cv2.warpAffine(mcanvas, M, (diag, diag), borderValue=0)

    cx, cy = int(center[0]), int(center[1])
    x0, y0 = cx - diag // 2, cy - diag // 2
    x1, y1 = x0 + diag, y0 + diag

    # 计算与场景的合法交集区域
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(scene.shape[1], x1), min(scene.shape[0], y1)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    sub = canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    msub = mcanvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    a = (msub / 255.0)[..., None]

    if shadow:
        sh = cv2.GaussianBlur(msub, (0, 0), 14).astype(np.float32) / 255.0
        sh = np.roll(sh, (14, 10), axis=(0, 1))
        sh3 = sh[..., None]
        region = scene[sy0:sy1, sx0:sx1].astype(np.float32)
        region = region * (1.0 - 0.55 * sh3) + 235 * (0.55 * sh3 * 0.25)
        scene[sy0:sy1, sx0:sx1] = np.clip(region, 0, 255).astype(np.uint8)

    region = scene[sy0:sy1, sx0:sx1].astype(np.float32)
    region = sub.astype(np.float32) * a + region * (1 - a)
    scene[sy0:sy1, sx0:sx1] = np.clip(region, 0, 255).astype(np.uint8)

    ys, xs = np.where(msub > 0)
    bbox = [int(sx0 + xs.min()), int(sy0 + ys.min()), int(sx0 + xs.max()), int(sy0 + ys.max())]
    return bbox


def add_noise(img, sigma=2.0, gamma=1.0):
    f = img.astype(np.float32) / 255.0
    f = np.clip(f ** gamma, 0, 1)
    noise = np.random.normal(0, sigma, f.shape).astype(np.float32) / 255.0
    f = np.clip((f + noise) * 255, 0, 255)
    return f.astype(np.uint8)


def jpeg_roundtrip(img, q=88):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def gen_registration(meta, n_views=8, seed=2026):
    rng = random.Random(seed)
    os.makedirs(REG, exist_ok=True)
    for s in meta:
        crop, cmask = load_product(s["sku"])
        outdir = os.path.join(REG, s["sku"])
        os.makedirs(outdir, exist_ok=True)
        for i in range(n_views):
            canvas = np.full((720, 720, 3), 255, np.uint8)
            angle = rng.uniform(-28, 28)
            if i % 4 == 0:
                angle += 180 if rng.random() < 0.5 else 0      # 背面/倒置视角
            th = rng.randint(300, 470)
            paste(canvas, crop, cmask, (360, 360), angle, th, shadow=False)
            canvas = add_noise(canvas, sigma=1.8, gamma=rng.uniform(0.96, 1.04))
            canvas = jpeg_roundtrip(canvas, rng.choice([85, 90, 94]))
            imwrite_u(os.path.join(outdir, f"{i:02d}.png"), canvas)
        print(f"[register] {s['sku']} × {n_views}")


def gen_scenes(meta, n=40, seed=7, out_dir=SCN):
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    labels = []
    for k in range(n):
        W, H = 1280, 960
        canvas = np.full((H, W, 3), 255, np.uint8)
        cnt = rng.randint(2, 5)
        picks = rng.sample(meta, cnt)
        placed = []
        used = []
        items = []
        for s in picks:
            crop, cmask = load_product(s["sku"])
            for _try in range(40):
                th = rng.randint(230, 420)
                cx = rng.randint(140, W - 140)
                cy = rng.randint(160, H - 120)
                rw = th * rng.uniform(0.55, 0.95)
                if all(abs(cx - ux) > (rw + uw) * 0.72 or abs(cy - uy) > (th + uh) * 0.78
                       for ux, uy, uw, uh in used):
                    break
            angle = rng.uniform(-35, 35)
            bbox = paste(canvas, crop, cmask, (cx, cy), angle, th)
            used.append((cx, cy, rw, th))
            if bbox:
                items.append({"sku": s["sku"], "name": s["name"], "price": s["price"],
                              "box": bbox})
        canvas = add_noise(canvas, sigma=2.2, gamma=rng.uniform(0.95, 1.05))
        canvas = jpeg_roundtrip(canvas, rng.choice([80, 85, 90]))
        fn = f"scene_{k:03d}.png"
        imwrite_u(os.path.join(out_dir, fn), canvas)
        labels.append({"file": fn, "items": items, "count": len(items)})
    with open(os.path.join(out_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"[scenes] {n} -> {out_dir}")


def main():
    np.random.seed(0)
    meta = build_products()
    gen_registration(meta, n_views=8)
    gen_scenes(meta, n=40, seed=7, out_dir=SCN)
    gen_scenes(meta, n=20, seed=99, out_dir=TEST)
    with open(os.path.join(ROOT, "dataset", "sku_meta.json"), "w", encoding="utf-8") as f:
        json.dump([{k: s[k] for k in ("sku", "name", "price", "pack")} for s in meta],
                  f, ensure_ascii=False, indent=2)
    print("done")


if __name__ == "__main__":
    main()

