# -*- coding: utf-8 -*-
"""
智慧商超 AI 收银台 · 后端服务

启动：
    D:\\ProgramData\\Anaconda3\\python.exe app\\server.py            # 默认 0.0.0.0:8000
    python app\\server.py --port 8080 --arch resnet101

接口：
    GET  /                     收银端页面（手机/电脑通用）
    GET  /api/health           健康检查、设备与库存统计
    GET  /api/sku              商品列表
    POST /api/sku              新增/修改商品 {sku_id,name,price,pack}
    DELETE /api/sku/<id>       删除商品（连同特征）
    POST /api/seed             一键载入演示商品（19 个 SKU + 多角度注册图）
    POST /api/register         商品注册（multipart: sku_id + files[]，或 JSON: images=[base64]）
    POST /api/recognize        商品识别（multipart: image，或 JSON: image=base64, track_id）
    POST /api/checkout         结算下单 {items:[{sku_id,name,price,qty}]}
    GET  /api/orders           订单列表
"""
import argparse
import io
import json
import os
import socket
import sys
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory

if getattr(sys, "frozen", False):
    # 打包成 exe 后：代码在 _internal，静态页/模型/数据库放在 exe 同级的 app 目录
    BASE = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "app")
else:
    BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from core.imgio import b64_to_img, imread_u, img_to_b64
from core.pipeline import CheckoutPipeline

ROOT = os.path.dirname(BASE)
DATA_DIR = os.path.join(BASE, "data")
STATIC_DIR = os.path.join(BASE, "static")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

_pipe = None
_lock = threading.Lock()
CFG = {
    "arch": "densenet121",
    "detector": "yolo",
    "yolo_weights": os.path.join(BASE, "models", "yolo_product.pt"),
    "yolo_conf": 0.30,
    "threshold": 0.62,
    "margin_min": 0.03,
}
SSL_PORT = 0          # 0 表示未开 HTTPS；开了以后手机浏览器才能调用摄像头
HTTP_PORT = 8000


def ensure_cert(cert_path, key_path):
    """生成/复用自签名证书（带局域网 IP 的 SAN），供手机 HTTPS 访问使用。"""
    if os.path.exists(cert_path) and os.path.exists(key_path):
        return cert_path, key_path
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "SmartMarket"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "SmartMarket AI"),
    ])
    alt = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    for ip in local_ips():
        try:
            alt.append(x509.IPAddress(ipaddress.ip_address(ip)))
        except ValueError:
            pass
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject).issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.utcnow() - datetime.timedelta(days=1))
        .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(alt), critical=False)
        .sign(key, hashes.SHA256())
    )
    os.makedirs(os.path.dirname(cert_path), exist_ok=True)
    with open(key_path, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM,
                                  serialization.PrivateFormat.TraditionalOpenSSL,
                                  serialization.NoEncryption()))
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def pipe():
    global _pipe
    if _pipe is None:
        _pipe = CheckoutPipeline(DATA_DIR, models_dir=os.path.join(BASE, "models"),
                                 arch=CFG["arch"], detector=CFG["detector"],
                                 yolo_weights=CFG["yolo_weights"], yolo_conf=CFG["yolo_conf"])
        _pipe.threshold = CFG["threshold"]
        _pipe.margin_min = CFG["margin_min"]
    return _pipe


def _json_err(msg, code=400):
    return jsonify({"ok": False, "msg": msg}), code


# ------------------------------------------------------------------ 页面
@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/manifest.json")
def manifest():
    return send_from_directory(STATIC_DIR, "manifest.json")


@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(STATIC_DIR, "sw.js")
    resp.headers["Service-Worker-Allowed"] = "/"
    return resp


@app.route("/data/covers/<path:name>")
def covers(name):
    return send_from_directory(os.path.join(DATA_DIR, "covers"), name)


@app.route("/api/qr")
def qr_png():
    """把手机访问地址生成二维码，页面上直接扫。"""
    text = request.args.get("text") or ("https://%s:%d" % (get_lan_ip(), SSL_PORT or HTTP_PORT))
    try:
        import qrcode
    except ImportError:
        return _json_err("缺少 qrcode 依赖：pip install qrcode[pil]", 500)
    img = qrcode.make(text)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    resp = send_file(buf, mimetype="image/png")
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ------------------------------------------------------------------ 基础
@app.route("/api/health")
def health():
    p = pipe()
    import torch
    return jsonify({
        "ok": True,
        "device": "GPU " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "arch": p.ext.arch,
        "sku_count": len(p.db.list_sku()),
        "feature_count": p.db.feature_count(),
        "dim": p.db.dim or 0,
        "threshold": p.threshold,
        "margin_min": p.margin_min,
        "lan_ip": get_lan_ip(),
        "http_url": "http://%s:%d" % (get_lan_ip(), HTTP_PORT),
        "ssl_url": ("https://%s:%d" % (get_lan_ip(), SSL_PORT)) if SSL_PORT else None,
        "ssl_port": SSL_PORT or None,
    })


@app.route("/api/sku", methods=["GET"])
def sku_list():
    return jsonify({"ok": True, "items": pipe().db.list_sku()})


@app.route("/api/sku", methods=["POST"])
def sku_upsert():
    d = request.get_json(force=True, silent=True) or request.form
    sku_id = (d.get("sku_id") or "").strip() or ("SKU" + time.strftime("%H%M%S"))
    name = (d.get("name") or "").strip()
    if not name:
        return _json_err("商品名称不能为空")
    try:
        price = float(d.get("price") or 0)
    except ValueError:
        return _json_err("价格必须是数字")
    pipe().db.upsert_sku(sku_id, name, price, d.get("pack", ""), d.get("barcode", ""))
    return jsonify({"ok": True, "sku": pipe().db.get_sku(sku_id)})


@app.route("/api/sku/<sku_id>", methods=["DELETE"])
def sku_delete(sku_id):
    pipe().db.delete_sku(sku_id)
    return jsonify({"ok": True})


# ------------------------------------------------------------------ 注册
def _collect_images():
    """从 multipart 或 JSON 里取出所有待注册图片。"""
    imgs = []
    if "files" in request.files:
        for f in request.files.getlist("files"):
            data = f.read()
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                imgs.append(im)
    body = request.get_json(force=True, silent=True) or {}
    for b64 in body.get("images", []) or []:
        im = b64_to_img(b64)
        if im is not None:
            imgs.append(im)
    one = request.files.get("image")
    if one is not None:
        im = cv2.imdecode(np.frombuffer(one.read(), np.uint8), cv2.IMREAD_COLOR)
        if im is not None:
            imgs.append(im)
    if not imgs and body.get("image"):
        im = b64_to_img(body["image"])
        if im is not None:
            imgs.append(im)
    return imgs


@app.route("/api/register", methods=["POST"])
def register():
    d = request.get_json(force=True, silent=True) or {}
    sku_id = (d.get("sku_id") or request.form.get("sku_id") or "").strip()
    name = (d.get("name") or request.form.get("name") or "").strip()
    price = d.get("price", request.form.get("price"))
    pack = d.get("pack", request.form.get("pack", ""))

    if not sku_id and not name:
        return _json_err("请提供 sku_id 或商品名称")
    p = pipe()
    if name:
        if not sku_id:
            sku_id = "SKU" + time.strftime("%Y%m%d%H%M%S")
        try:
            price_v = float(price) if price not in (None, "", "null") else 0.0
        except ValueError:
            price_v = 0.0
        exist = p.db.get_sku(sku_id)
        if not exist or exist.get("name") != name or price_v:
            p.db.upsert_sku(sku_id, name, price_v, pack)

    imgs = _collect_images()
    if not imgs:
        return _json_err("没有收到图片")
    with _lock:
        r = p.register(sku_id, imgs, source="api")
    if not r["ok"]:
        return _json_err(r.get("msg", "注册失败"))
    return jsonify({"ok": True, "sku_id": sku_id, "added": r["added"],
                    "stat": r.get("stat"), "conflict_skus": r.get("conflict_skus", []),
                    "per_sku": r.get("per_sku"),
                    "cover": r.get("cover"), "feature_count": p.db.feature_count()})


# ------------------------------------------------------------------ 识别
@app.route("/api/recognize", methods=["POST"])
def recognize():
    body = request.get_json(force=True, silent=True) or {}
    img = None
    if "image" in request.files:
        img = cv2.imdecode(np.frombuffer(request.files["image"].read(), np.uint8),
                           cv2.IMREAD_COLOR)
    elif body.get("image"):
        img = b64_to_img(body["image"])
    if img is None:
        return _json_err("没有收到图片")

    # 长边限制到 1600，兼顾速度与细节
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        s = 1600.0 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    p = pipe()
    with _lock:
        res = p.recognize(img, annotate=True)
        # 每件商品附一张缩略图：前端列表展示 + 未注册商品一键补注册
        for it in res["items"]:
            x0, y0, x1, y1 = it["bbox"]
            crop = img[max(0, y0):y1, max(0, x0):x1]
            if crop.size:
                ch, cw = crop.shape[:2]
                m = max(ch, cw)
                if m > 150:
                    s = 150.0 / m
                    crop = cv2.resize(crop, (int(cw * s), int(ch * s)))
                it["crop"] = img_to_b64(crop, ".jpg", 78)
    res["image"] = img_to_b64(res["image"], ".jpg", 82)
    res["ok"] = True
    res["matched"] = sum(1 for i in res["items"] if i["status"] == "matched")
    res["unknown"] = sum(1 for i in res["items"] if i["status"] != "matched")
    return jsonify(res)


# ------------------------------------------------------------------ 实时流
@app.route("/api/detect", methods=["POST"])
def detect_stream():
    """摄像头实时帧识别：只回目标框与商品信息，不回传图片，尽量轻。"""
    img = None
    if "image" in request.files:
        img = cv2.imdecode(np.frombuffer(request.files["image"].read(), np.uint8),
                           cv2.IMREAD_COLOR)
    else:
        body = request.get_json(force=True, silent=True) or {}
        if body.get("image"):
            img = b64_to_img(body["image"])
    if img is None:
        return _json_err("没有收到画面")

    h, w = img.shape[:2]
    if max(h, w) > 1280:
        s = 1280.0 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    p = pipe()
    with _lock:
        res = p.recognize(img, annotate=False)
    sku_map = {s["sku_id"]: s for s in p.db.list_sku()}
    items = []
    for it in res["items"]:
        meta = sku_map.get(it.get("sku_id") or "", {})
        items.append({
            "bbox": it["bbox"],
            "status": it["status"],
            "sku_id": it.get("sku_id"),
            "name": it.get("name"),
            "price": it.get("price"),
            "score": it.get("score"),
            "margin": it.get("margin"),
            "candidates": it.get("candidates"),
            "cover": meta.get("cover"),
        })
    return jsonify({"ok": True, "count": len(items),
                    "matched": sum(1 for i in items if i["status"] == "matched"),
                    "items": items, "elapsed": res["elapsed"], "w": w, "h": h})


# ------------------------------------------------------------------ 结算
@app.route("/api/checkout", methods=["POST"])
def checkout():
    body = request.get_json(force=True, silent=True) or {}
    items = body.get("items") or []
    if not items:
        return _json_err("购物车为空")
    with _lock:
        res = pipe().checkout(items)
    return jsonify({"ok": True, **res})


@app.route("/api/orders", methods=["GET"])
def orders():
    return jsonify({"ok": True, "items": pipe().db.list_orders()})


# ------------------------------------------------------------------ 演示初始化
@app.route("/api/seed", methods=["POST"])
def seed():
    # 优先使用扩充后的 19 SKU 商品库（catalog.json + registration2）
    meta = os.path.join(ROOT, "dataset", "catalog.json")
    reg = os.path.join(ROOT, "dataset", "registration2")
    if not os.path.exists(meta):
        meta = os.path.join(ROOT, "dataset", "sku_meta.json")
        reg = os.path.join(ROOT, "dataset", "registration")
    if not os.path.exists(meta):
        return _json_err("未找到演示数据集，请先运行 tools/prepare_demo_dataset.py")
    with _lock:
        r = pipe().seed_demo(meta, reg)
    return jsonify({"ok": True, **r})


def get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def local_ips():
    """本机所有局域网 IPv4，证书 SAN 和二维码都用得上。"""
    ips = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    lan = get_lan_ip()
    if lan not in ips:
        ips.append(lan)
    return [ip for ip in ips if not ip.startswith("169.254.")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ssl-port", type=int, default=8443,
                    help="手机 HTTPS 端口（手机浏览器只有 HTTPS 才允许调摄像头），0=关闭")
    ap.add_argument("--arch", default="densenet121")
    ap.add_argument("--threshold", type=float, default=0.62)
    ap.add_argument("--margin-min", type=float, default=0.03,
                    help="top1 必须领先 top2 的分数，低于该值时判 unknown")
    ap.add_argument("--detector", default="yolo", choices=["yolo", "cv"],
                    help="检测后端：yolo=训练好的 YOLOv8 单类检测器；cv=经典颜色分割")
    ap.add_argument("--yolo-weights", default=os.path.join(BASE, "models", "yolo_product.pt"))
    ap.add_argument("--yolo-conf", type=float, default=0.30)
    args = ap.parse_args()

    CFG.update(arch=args.arch, detector=args.detector, yolo_weights=args.yolo_weights,
               yolo_conf=args.yolo_conf, threshold=args.threshold,
               margin_min=args.margin_min)
    global SSL_PORT, HTTP_PORT
    HTTP_PORT = args.port
    SSL_PORT = args.ssl_port or 0

    print("=" * 58)
    print(" 智慧商超 AI 收银台 正在启动 ...")
    global _pipe
    _pipe = CheckoutPipeline(DATA_DIR, models_dir=os.path.join(BASE, "models"), arch=args.arch,
                             detector=args.detector, yolo_weights=args.yolo_weights,
                             yolo_conf=args.yolo_conf)
    _pipe.threshold = args.threshold
    _pipe.margin_min = args.margin_min
    import torch
    dev = "GPU " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(" 检测：%s，识别：%s（%s），特征维度 %s" % (
        "YOLOv8 单类检测器" if args.detector == "yolo" else "经典颜色分割",
        args.arch, dev, _pipe.db.dim or "待注册"))
    print(" 商品：%d 个，特征：%d 条，阈值 %.2f" % (len(_pipe.db.list_sku()), _pipe.db.feature_count(),
                                            _pipe.threshold))
    ip = get_lan_ip()
    print(" 电脑访问：http://127.0.0.1:%d" % args.port)
    print(" 手机访问：http://%s:%d   （需与电脑同一 WiFi）" % (ip, args.port))

    from werkzeug.serving import make_server
    servers = []
    srv = make_server(args.host, args.port, app, threaded=True)
    servers.append(srv)

    if SSL_PORT:
        try:
            cert, key = ensure_cert(os.path.join(DATA_DIR, "cert.pem"), os.path.join(DATA_DIR, "key.pem"))
            https_srv = make_server(args.host, SSL_PORT, app, threaded=True,
                                    ssl_context=(cert, key))
            servers.append(https_srv)
            print(" 手机扫码（HTTPS，可直接调摄像头）：https://%s:%d" % (ip, SSL_PORT))
        except Exception as e:
            SSL_PORT = 0
            print(" HTTPS 启动失败（手机摄像头将不可用）：%s" % e)

    print("=" * 58)
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers]
    for t in threads:
        t.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        for s in servers:
            s.shutdown()


if __name__ == "__main__":
    main()



