# -*- coding: utf-8 -*-
"""对线上 /api/recognize 跑目录外 11 张，看有多少被误判成目录内 SKU（会扣错钱）。"""
import glob
import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNK = os.path.join(ROOT, "dataset", "_unknown")
URL = os.environ.get("SM_URL", "http://127.0.0.1:8000/api/recognize")


def post(path):
    with open(path, "rb") as f:
        data = f.read()
    body = b"--BOUND\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\n" \
           b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n--BOUND--\r\n"
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "multipart/form-data; boundary=BOUND"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))


files = sorted(glob.glob(os.path.join(UNK, "u*.jpg")))
bad = fail = 0
wrong_items = []
for f in files:
    try:
        j = post(f)
    except Exception as e:
        fail += 1
        print("%-28s 请求失败 %s" % (os.path.basename(f), e))
        continue
    items = j.get("items") or []
    flags = []
    for it in items:
        if it.get("status") == "matched":
            flags.append("%s %.3f/%.3f %s" % (it.get("name","?")[:14], it.get("score") or 0, it.get("margin") or 0, it.get("via","?")))
            bad += 1
            wrong_items.append((os.path.basename(f), it.get("name"), it.get("score"), it.get("margin")))
    print("%-28s 框%d  %s" % (os.path.basename(f), len(items), "；".join(flags) if flags else "全部拒识"))
print("\n误放行 %d 处 / %d 张图（请求失败 %d）" % (bad, len(files) - fail, fail))
for w in wrong_items:
    print("  ! %-26s → %-18s %.3f/%.3f" % w)

