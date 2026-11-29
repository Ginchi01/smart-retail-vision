"""从网络采集商品白底图 → 质量筛选 → 抠图，生成数据集商品库。

流程：候选 URL 批量下载 → 白底/单主体质量打分 → 每 SKU 取最优 → 剪影抠图 → 拼审阅图。
用法：python tools/fetch_products.py [--sheet]
"""
import hashlib
import json
import os
import sys

import cv2
import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "dataset", "raw2")
PROD = os.path.join(ROOT, "dataset", "products2")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from prepare_demo_dataset import extract_silhouette, imread_u, imwrite_u  # noqa: E402

# 每个 SKU 给 2~4 个候选，脚本自动挑白底最干净、主体最完整的那张
CATALOG = [
    {"sku_id": "SKU009", "name": "上好佳鲜虾片40g", "price": 4.0, "pack": "袋装",
     "urls": ["https://aka.doubaocdn.com/l/bIohXV8VHA", "https://aka.doubaocdn.com/l/LkFvjLRTSv",
              "https://aka.doubaocdn.com/l/qrVoN3HSF2", "https://aka.doubaocdn.com/l/maWZpo3jbU"]},
    {"sku_id": "SKU010", "name": "旺旺雪饼84g", "price": 6.0, "pack": "袋装",
     "urls": ["https://aka.doubaocdn.com/l/0ihX3TpvyB", "https://aka.doubaocdn.com/l/UTvU8N11RN"]},
    {"sku_id": "SKU011", "name": "三只松鼠每日坚果", "price": 9.9, "pack": "袋装",
     "urls": ["https://aka.doubaocdn.com/l/xMsOJaxufJ", "https://aka.doubaocdn.com/l/kNJ9TrXVjw"]},
    {"sku_id": "SKU012", "name": "伊利安慕希原味205g", "price": 5.5, "pack": "盒装",
     "urls": ["https://aka.doubaocdn.com/l/zQ7A6JOmar", "https://aka.doubaocdn.com/l/B1IXOyon6D"]},
    {"sku_id": "SKU013", "name": "德芙丝滑牛奶巧克力", "price": 15.9, "pack": "盒装",
     "urls": ["https://aka.doubaocdn.com/l/IYTkZapHzA", "https://aka.doubaocdn.com/l/xamMEGVqDx",
              "https://aka.doubaocdn.com/l/umxktCJB4I"]},
    {"sku_id": "SKU014", "name": "士力架花生夹心盒装", "price": 12.9, "pack": "盒装",
     "urls": ["https://aka.doubaocdn.com/l/scFmBlHP6U", "https://aka.doubaocdn.com/l/gHYduTjh1A"]},
    {"sku_id": "SKU015", "name": "特仑苏纯牛奶礼盒", "price": 65.0, "pack": "盒装",
     "urls": ["https://aka.doubaocdn.com/l/ipbiuDo5Xx", "https://aka.doubaocdn.com/l/V6pD4MwtlK"]},
    {"sku_id": "SKU016", "name": "可口可乐500ml瓶装", "price": 4.0, "pack": "瓶装",
     "urls": ["https://aka.doubaocdn.com/l/s7RcQU6kCX", "https://aka.doubaocdn.com/l/REU6dcAnZg"]},
    {"sku_id": "SKU017", "name": "康师傅冰红茶500ml", "price": 3.5, "pack": "瓶装",
     "urls": ["https://aka.doubaocdn.com/l/SSS144Zyfg", "https://aka.doubaocdn.com/l/zXta4mdnen"]},
    {"sku_id": "SKU018", "name": "百岁山矿泉水570ml", "price": 3.0, "pack": "瓶装",
     "crop": [0.0, 0.02, 0.38, 1.0],      # 原图是「瓶+整箱」，只要左边瓶子
     "urls": ["https://aka.doubaocdn.com/l/8uAjrYghVn", "https://aka.doubaocdn.com/l/VZgu2MMsCt"]},
    {"sku_id": "SKU019", "name": "雪碧330ml罐装", "price": 3.0, "pack": "罐装",
     "urls": ["https://aka.doubaocdn.com/l/iUoS4AHCY3", "https://aka.doubaocdn.com/l/lRKKaH1dkY"]},
    {"sku_id": "SKU020", "name": "红牛维生素250ml", "price": 6.0, "pack": "罐装",
     "crop": [0.42, 0.0, 1.0, 1.0],        # 原图左边是营养成分表，只要罐子
     "urls": ["https://aka.doubaocdn.com/l/TKb8nLBd48", "https://aka.doubaocdn.com/l/Cm7MiYcJLo"]},
    {"sku_id": "SKU021", "name": "青岛啤酒330ml罐装", "price": 5.0, "pack": "罐装",
     "urls": ["https://aka.doubaocdn.com/l/O5ZhvFnah3", "https://aka.doubaocdn.com/l/mkUBMEE7Z5"]},
    {"sku_id": "SKU022", "name": "旺仔牛奶145ml罐装", "price": 4.5, "pack": "罐装",
     "crop": [0.0, 0.12, 0.44, 0.95],      # 原图是两罐+广告字，取左边单罐
     "urls": ["https://aka.doubaocdn.com/l/AXrsgEbdpc", "https://aka.doubaocdn.com/l/kV59xjF46a"]},
]


def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return True
    try:
        r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200 or len(r.content) < 10000:
            return False
        with open(path, "wb") as f:
            f.write(r.content)
        return True
    except Exception:
        return False


def score(bgr):
    """白底单主体质量分：越高越适合做抠图素材。"""
    h, w = bgr.shape[:2]
    if min(h, w) < 300:
        return -1, {}
    idx = np.zeros(bgr.shape[:2], bool)
    idx[:3, :] = idx[-3:, :] = True
    idx[:, :3] = idx[:, -3:] = True
    border = bgr[idx]
    lb = cv2.cvtColor(border.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB)[:, 0, 0]
    white = float(np.mean(lb))                      # 边框亮度
    uniform = float(np.std(lb))                     # 边框方差（越小背景越干净）
    mask = extract_silhouette(bgr)
    area = float((mask > 0).mean())                 # 主体占比
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return -1, {}
    fill = float(cv2.contourArea(cv2.findContours(mask, cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE)[0][0]) / max(1, (xs.max() - xs.min()) * (ys.max() - ys.min())))
    s = (white - 190) * 0.5 - uniform * 2 + (0.9 - abs(area - 0.45)) * 60 + fill * 20
    return round(s, 2), {"white": round(white, 1), "std": round(uniform, 1),
                         "area": round(area, 3), "fill": round(fill, 2)}


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(PROD, exist_ok=True)
    meta, fails = [], []
    for s in CATALOG:
        best = None
        for i, url in enumerate(s["urls"]):
            ext = ".png"
            p = os.path.join(RAW, s["sku_id"] + "_%d%s" % (i, ext))
            if not download(url, p):
                print("  [skip] %s 下载失败 %s" % (s["sku_id"], url[-8:]))
                continue
            bgr = imread_u(p)
            if bgr is None:
                continue
            if s.get("crop"):                      # 手工裁掉广告字/多主体部分
                fx0, fy0, fx1, fy1 = s["crop"]
                h, w = bgr.shape[:2]
                bgr = bgr[int(h * fy0):int(h * fy1), int(w * fx0):int(w * fx1)]
            sc, info = score(bgr)
            print("  [cand] %s #%d score=%.2f %s" % (s["sku_id"], i, sc, info))
            if sc > 0 and (best is None or sc > best[0]):
                best = (sc, p, bgr)
        if best is None:
            fails.append(s["sku_id"])
            continue
        bgr = best[2]
        mask = extract_silhouette(bgr)
        ys, xs = np.where(mask > 0)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        pad = 6
        y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
        y1, x1 = min(bgr.shape[0] - 1, y1 + pad), min(bgr.shape[1] - 1, x1 + pad)
        crop, cmask = bgr[y0:y1 + 1, x0:x1 + 1], mask[y0:y1 + 1, x0:x1 + 1]
        imwrite_u(os.path.join(PROD, s["sku_id"] + ".png"), crop)
        imwrite_u(os.path.join(PROD, s["sku_id"] + "_mask.png"), cmask)
        m = {k: s[k] for k in ("sku_id", "name", "price", "pack")}
        m.update({"w": int(crop.shape[1]), "h": int(crop.shape[0]),
                  "score": best[0], "src": os.path.basename(best[1])})
        meta.append(m)
        print("[ok] %s %-16s %dx%d score=%.2f" % (s["sku_id"], s["name"],
              crop.shape[1], crop.shape[0], best[0]))

    with open(os.path.join(PROD, "products_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 审阅图：每行 7 个商品缩略图，下方写 SKU 与名称
    if meta:
        cols, th = 7, 190
        rows = (len(meta) + cols - 1) // cols
        sheet = np.full((rows * (th + 34), cols * th, 3), 255, np.uint8)
        for i, m in enumerate(meta):
            im = imread_u(os.path.join(PROD, m["sku_id"] + ".png"))
            sc = min(th / im.shape[1], th / im.shape[0])
            im = cv2.resize(im, (int(im.shape[1] * sc), int(im.shape[0] * sc)))
            r, c = i // cols, i % cols
            y = r * (th + 34) + (th - im.shape[0]) // 2
            x = c * th + (th - im.shape[1]) // 2
            sheet[y:y + im.shape[0], x:x + im.shape[1]] = im
            cv2.putText(sheet, m["sku_id"], (c * th + 6, r * (th + 34) + th + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        imwrite_u(os.path.join(ROOT, "dataset", "_products2_sheet.png"), sheet)
        print("审阅图 -> dataset/_products2_sheet.png")

    print("\n共 %d 个 SKU，失败 %d 个：%s" % (len(meta), len(fails), fails))


if __name__ == "__main__":
    main()
