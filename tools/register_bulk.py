# -*- coding: utf-8 -*-
"""
批量注册：把一个文件夹里的多角度商品图一次性灌进特征库

用法：
    # 直接走本地特征库（不需要服务在跑）
    python tools/register_bulk.py --dir dataset/registration/SKU001 ^
        --sku SKU009 --name "统一老坛酸菜面" --price 4.8 --pack 袋装

    # 或者走正在运行的服务（推荐，会同时写封面/更新商品信息）
    python tools/register_bulk.py --dir D:\\photos\\sku --name "某某薯片" --price 7.5 ^
        --pack 袋装 --server http://127.0.0.1:8000
"""
import argparse
import glob
import os
import sys

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG", "*.bmp")


def list_images(d):
    out = []
    for e in EXTS:
        out += glob.glob(os.path.join(d, e))
    return sorted(set(out))


def via_server(files, sku, name, price, pack, server):
    data = {"sku_id": sku or "", "name": name, "price": price, "pack": pack}
    handles = []
    try:
        multipart = []
        for f in files:
            fh = open(f, "rb")
            handles.append(fh)
            multipart.append(("files", (os.path.basename(f), fh, "image/jpeg")))
        r = requests.post(server.rstrip("/") + "/api/register", data=data,
                          files=multipart, timeout=180)
        print("[server] %s" % r.status_code, r.text[:300])
    finally:
        for fh in handles:
            fh.close()


def via_local(files, sku, name, price, pack):
    from core.imgio import imread_u
    from core.pipeline import CheckoutPipeline
    p = CheckoutPipeline(os.path.join(ROOT, "app", "data"),
                         models_dir=os.path.join(ROOT, "app", "models"))
    if not sku:
        import time
        sku = "SKU" + time.strftime("%Y%m%d%H%M%S")
    p.db.upsert_sku(sku, name, price, pack)
    imgs = [imread_u(f) for f in files]
    imgs = [i for i in imgs if i is not None]
    r = p.register(sku, imgs, source="bulk")
    print("[local] %s" % r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="图片文件夹（同一商品的多角度图）")
    ap.add_argument("--sku", default="", help="SKU 编号，留空自动生成")
    ap.add_argument("--name", required=True)
    ap.add_argument("--price", type=float, default=0.0)
    ap.add_argument("--pack", default="", help="袋装/盒装/瓶装/罐装")
    ap.add_argument("--server", default="", help="填写则走 HTTP 接口")
    args = ap.parse_args()

    files = list_images(args.dir)
    if not files:
        print("目录里没有图片：" + args.dir)
        return
    print("待注册 %d 张" % len(files))
    if args.server:
        via_server(files, args.sku, args.name, args.price, args.pack, args.server)
    else:
        via_local(files, args.sku, args.name, args.price, args.pack)


if __name__ == "__main__":
    main()
