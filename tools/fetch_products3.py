"""第三批商品采集（SKU023~SKU026）：复用 fetch_products 的下载/质检/抠图逻辑。

用法：python tools/fetch_products3.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fetch_products as fp  # noqa: E402

fp.RAW = os.path.join(ROOT, "dataset", "raw3")
fp.PROD = os.path.join(ROOT, "dataset", "products3")
fp.CATALOG = [
    {"sku_id": "SKU023", "name": "芬达橙味汽水330ml", "price": 3.0, "pack": "罐装",
     "urls": ["https://aka.doubaocdn.com/l/yasVn1sE6X", "https://aka.doubaocdn.com/l/fmETbZOAiQ",
              "https://aka.doubaocdn.com/l/5VVyS2cISp"]},
    {"sku_id": "SKU024", "name": "百事可乐330ml", "price": 3.5, "pack": "罐装",
     "crop": [0.0, 0.0, 0.52, 1.0],      # 原图是正/背两罐，只要左罐
     "urls": ["https://aka.doubaocdn.com/l/uKGemmNDET", "https://aka.doubaocdn.com/l/tMNcYs9tTB",
              "https://aka.doubaocdn.com/l/baUcNJHfkK"]},
    {"sku_id": "SKU025", "name": "脉动青柠味600ml", "price": 5.0, "pack": "瓶装",
     "urls": ["https://aka.doubaocdn.com/l/PgKptjqApS", "https://aka.doubaocdn.com/l/KSUVPebf2C",
              "https://aka.doubaocdn.com/l/gIufGMzDZe"]},
    {"sku_id": "SKU026", "name": "好丽友巧克力派6枚", "price": 9.9, "pack": "盒装",
     "urls": ["https://aka.doubaocdn.com/l/YSRFg4ojLl", "https://aka.doubaocdn.com/l/FsKnQWN7mf",
              "https://aka.doubaocdn.com/l/iru0jUVHVa"]},
]

if __name__ == "__main__":
    fp.main()
