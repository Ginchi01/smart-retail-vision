# -*- coding: utf-8 -*-
"""在 README 末尾追加“实拍商品入库”一节（幂等）。"""
import io

P = r"C:\Users\芦靖琪\Desktop\智慧商超\README.md"
MARK = "## 实拍商品入库（用手机拍的照片直接建 SKU）"
SEC = """
---

## 实拍商品入库（用手机拍的照片直接建 SKU）

价格照抄货架价，用手机拍一张正面照即可入对应 SKU，不需要重训模型：

| SKU | 商品 | 价格 |
|---|---|---|
| SKU027 | 光明新鲜牧场牛乳 950ml | ¥9.90 |
| SKU028 | 新希望华西高钙鲜牛乳 900ml | ¥9.90 |
| SKU029 | 心相印茶语经典手帕纸（小包） | ¥1.00 |
| SKU030 | 维达抽纸 | ¥4.00 |

- 入库方式：收银页「注册」上传照片，或 `POST /api/register`（`sku_id / name / price / pack` + `files[]` 可多张多角度）。系统自动抠图、提 1408 维特征、写封面，商品随即出现在收银台与商品库。
- 实拍图通常会被检测器切成几块（一件商品出 2~3 个框）。收银页已做合并：同一 SKU 且框拼在一起、或多框重叠（IoU>0.12）、或整幅只认出一个 SKU 时，只算 1 件，避免一杯奶扫出 2 件。
- 调试时可在地址后加 `?nodup=1` 关闭该合并逻辑，对比原始检测结果。
- 实拍图与多视角变体存放在 `docs\\real_products\\`，同时并入 `dataset\\registration2\\SKU027~030` 与 `dataset\\catalog.json`，重建商品库（`POST /api/seed`）时也会带上。
"""

if MARK in open(P, encoding="utf-8").read():
    print("already present")
else:
    with io.open(P, "a", encoding="utf-8") as f:
        f.write(SEC)
    print("appended")
