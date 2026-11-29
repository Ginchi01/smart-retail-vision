"""合并两批商品素材，生成统一商品档案 dataset/catalog.json。

只收录「图片 + 剪影 + 档案」三件齐全的 SKU，缺图自然跳过。
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "dataset")


def load_png_meta():
    """老数据集：dataset/products + sku_meta.json。"""
    meta_path = os.path.join(DS, "sku_meta.json")
    if not os.path.exists(meta_path):
        return []
    with open(meta_path, encoding="utf-8") as f:
        skus = json.load(f)
    out = []
    for s in skus:
        sid = s.get("sku_id") or s.get("sku")
        png = os.path.join(DS, "products", sid + ".png")
        msk = os.path.join(DS, "products", sid + "_mask.png")
        if os.path.exists(png) and os.path.exists(msk):
            out.append({"sku_id": sid, "name": s["name"], "price": s["price"],
                        "pack": s.get("pack", ""), "dir": "products"})
    return out


def load_products2_meta():
    """新采集数据集：dataset/products2 + products_meta.json。"""
    meta_path = os.path.join(DS, "products2", "products_meta.json")
    if not os.path.exists(meta_path):
        return []
    with open(meta_path, encoding="utf-8") as f:
        skus = json.load(f)
    out = []
    for s in skus:
        sid = s["sku_id"]
        png = os.path.join(DS, "products2", sid + ".png")
        msk = os.path.join(DS, "products2", sid + "_mask.png")
        if os.path.exists(png) and os.path.exists(msk):
            out.append({**s, "dir": "products2"})
    return out


def load_products3_meta():
    """第三批采集：dataset/products3 + products_meta.json。"""
    meta_path = os.path.join(DS, "products3", "products_meta.json")
    if not os.path.exists(meta_path):
        return []
    with open(meta_path, encoding="utf-8") as f:
        skus = json.load(f)
    out = []
    for s in skus:
        sid = s["sku_id"]
        png = os.path.join(DS, "products3", sid + ".png")
        msk = os.path.join(DS, "products3", sid + "_mask.png")
        if os.path.exists(png) and os.path.exists(msk):
            out.append({**s, "dir": "products3"})
    return out


def main():
    items = load_png_meta() + load_products2_meta() + load_products3_meta()
    seen, uniq = set(), []
    for it in items:
        if it["sku_id"] in seen:
            continue
        seen.add(it["sku_id"])
        uniq.append(it)
    path = os.path.join(DS, "catalog.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(uniq, f, ensure_ascii=False, indent=2)

    packs = {}
    for it in uniq:
        packs[it.get("pack", "未分类")] = packs.get(it.get("pack", "未分类"), 0) + 1
    print("商品库：%d 个 SKU -> %s" % (len(uniq), path))
    print("包装分布：%s" % packs)
    for it in uniq:
        print("  %-7s %-20s ¥%-6.1f %s" % (it["sku_id"], it["name"], it["price"], it["pack"]))


if __name__ == "__main__":
    main()
