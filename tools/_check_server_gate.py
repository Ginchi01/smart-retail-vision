"""验证重出的电脑端服务：华西实拍仍命中、/api/health 正常。"""
import json
import urllib.request

BASE = "http://127.0.0.1:8000"
IMG = r"C:\Users\芦靖琪\Documents\Tencent Files\1079450503\nt_qq\nt_data\Pic\2026-11\Ori\1d9a2240710a0c8d762815adb226c8cc.jpeg"

print(json.loads(urllib.request.urlopen(BASE + "/api/health", timeout=10).read()))

boundary = "----smoke"
with open(IMG, "rb") as f:
    data = f.read()
body = (
    ("--" + boundary + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"hx.jpg\"\r\n"
     "Content-Type: image/jpeg\r\n\r\n").encode() + data + ("\r\n--" + boundary + "--\r\n").encode()
)
req = urllib.request.Request(BASE + "/api/detect", body, {"Content-Type": "multipart/form-data; boundary=" + boundary})
r = json.loads(urllib.request.urlopen(req, timeout=60).read())
print("count", r["count"], "elapsed", r.get("elapsed"))
for it in r["items"]:
    print(it["status"], it.get("sku_id"), it.get("name"), it.get("price"), round(it.get("score", 0), 4), round(it.get("margin", 0), 4))
