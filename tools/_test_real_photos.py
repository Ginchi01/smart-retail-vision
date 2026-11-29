# -*- coding: utf-8 -*-
import requests

files = [
    r"C:\Users\芦靖琪\Downloads\IMG_20261127_143146.jpg",
    r"C:\Users\芦靖琪\Downloads\IMG_20261127_143149.jpg",
    r"C:\Users\芦靖琪\Downloads\IMG_20261127_143152.jpg",
    r"C:\Users\芦靖琪\Downloads\IMG_20261127_143156.jpg",
]
for f in files:
    with open(f, "rb") as fh:
        r = requests.post("http://127.0.0.1:8000/api/detect", files={"image": fh}, timeout=90)
    j = r.json()
    print(f.split("\\")[-1], "count", j["count"], "elapsed", j["elapsed"])
    for it in j["items"]:
        print("   ", it["status"], it.get("name"), it.get("score"), it["bbox"])
