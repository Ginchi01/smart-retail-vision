# -*- coding: utf-8 -*-
from PIL import Image
import requests

bg = Image.open("docs/demo/live_assets/bg.jpg").convert("RGB")
items = [("SKU008", 330, 0.24), ("SKU001", 340, 0.50), ("SKU004", 340, 0.76)]
img = bg.copy()
for sku, hh, cx in items:
    p = Image.open("docs/demo/live_assets/%s.png" % sku).convert("RGBA")
    w, h = p.size
    base = int(720 * 0.9)
    img.paste(p, (int(1280 * cx) - w // 2, base - h), p)
img.save("docs/demo/live_assets/_test_three.jpg", quality=85)

for name in ("_test_three",):
    r = requests.post("http://127.0.0.1:8000/api/detect",
                      files={"image": open("docs/demo/live_assets/%s.jpg" % name, "rb")}, timeout=60)
    j = r.json()
    print(name, "count", j["count"])
    for it in j["items"]:
        print("  ", it["status"], it.get("name"), it.get("score"), it["bbox"])

# 单独测每一件
for sku, hh, cx in items:
    img = bg.copy()
    p = Image.open("docs/demo/live_assets/%s.png" % sku).convert("RGBA")
    w, h = p.size
    img.paste(p, (int(1280 * 0.5) - w // 2, int(720 * 0.9) - h), p)
    img.save("docs/demo/live_assets/_one.jpg", quality=85)
    r = requests.post("http://127.0.0.1:8000/api/detect",
                      files={"image": open("docs/demo/live_assets/_one.jpg", "rb")}, timeout=60)
    j = r.json()
    print(sku, "count", j["count"], [(i["status"], i.get("name"), i.get("score")) for i in j["items"]])
