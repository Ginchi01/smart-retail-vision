# YOLO 检测模型说明

本系统检测环节用**自己训练的 YOLOv8n 单类检测器**，权重在 `app\models\yolo_product.pt`（6.5 MB）。
它只做一件事：在画面里找"商品"，输出像素级框；"框里是什么商品"仍由 DenseNet121 主干特征 + 余弦相似度负责。
所以**上新商品不需要重训检测器**——检测器只认"商品"这一个类，识别靠特征库。

---

## 1. 为什么要换掉经典分割

经典方案是"背景色估计 → 前景差图 → Otsu → 形态学 → 外轮廓"。它在白板单件场景好用，但：

- 商品紧贴就合并成一个框（实测漏检的主要来源）；
- 袋装皱褶、白瓶身、价签/营养成分表会被当成前景，产生"白框光晕"和多余碎片；
- 背景不是纯白就整体失效。

同一批 120 张测试图上：经典分割漏检 118 件，YOLO 漏检 1 件。

---

## 2. 数据是怎么来的（没有实物商品）

三类素材，全部脚本化，可重跑：

| 环节 | 脚本 | 做法 |
|---|---|---|
| 采集 | `tools\fetch_products.py` | 每个 SKU 给 2~4 个白底商品图链接，下载后自动质检：边框 LAB 亮度、边框标准差、主体面积占比、轮廓填充率打分，择优；非白底直接判负分丢弃 |
| 抠图 | `tools\fetch_products.py` + `tools\refine_masks.py` | 首轮 Otsu 剪影会带白框/价签残留，改为"边框中位色差固定阈值 + 主连通域（含面积≥35%主域且不贴边的同批连通域）+ 边界泛洪填内部空洞 + 1px 腐蚀"，23 个剪影逐个目检通过 |
| 商品库 | `tools\build_catalog.py` | 合并元数据为 `dataset\catalog.json`（27 SKU 素材 + 1 个实拍注册 = 28 SKU） |
| 注册集 | `tools\build_registration.py` | 每 SKU 8 个视角（旋转 + 倒置 + 5 种背景色 + 噪声 + JPEG）；实拍 SKU027~030 补增强视角，共 220 条；+ SKU031 手机实拍 4 条 = **224 条 / 7552 维**（`dataset\registration2` 下 27 个子目录，SKU031 由 `/api/register` 入库、无落盘目录） |

> 质量门控筛掉了 3 个素材（德芙、百岁山、旺仔牛奶）：候选图背景非白或一张图多主体，抠出来残缺，宁缺勿滥。

---

## 3. 训练集是怎么造的（`tools\build_yolo_dataset.py`）

不依赖人工标框：**把商品剪影贴到合成台面上，粘贴位置本身就是标注**。

- 背景：程序生成浅色台面（白 / 灰米 / 蓝 / 暖 五色 + 单通道低频噪声按通道缩放 + 35% 概率暗角）；
- 摆放：每张 2~7 件，随机旋转 ±28°、目标高度占画面 10%~30%，30% 的样本故意允许 IoU≤0.30 的紧贴/轻遮挡；
- 负样本：少量空场景，压误检；
- 退化：高斯噪声 + JPEG 质量 80~92 重压缩，模拟手机拍照。

产出 `dataset\yolo\`：train 1100 / val 150 / test 120，`data.yaml`（单类 `0: product`）+ `meta.json`（`{文件名: [{sku_id, bbox}]}`，测试集 GT 也来自这里）。

> 这是 **v1** 数据集。线上用的是 **v2**（`tools\build_yolo_dataset2.py`）：背景换成 12 张实拍货架/桌面（`dataset\bg_real`），规模 1600 train / 200 val，另有 28/8 张真实手机实拍做微调与留出验证，产物在 `dataset\yolo_v2`。v2 只用 23 个白底素材（`_mask` 重算过），但检测仍是单类，所以商品总数不影响检测器。

---

## 4. 训练配置与结果

```bat
:: v1（已完成，作为基线权重）
python tools\train_yolo.py --epochs 35 --batch 8 --imgsz 576 --workers 0 --name product_det_v3
:: v2（线上在用，从 v1 续训）
python tools\train_yolo_v2.py
```

| 项 | v1 | v2（线上在用） |
|---|---|---|
| 模型 | YOLOv8n（3.13 M 参数 / 8.6 GFLOPs） | 同左（6.20 MB） |
| 轮次 | 35 epoch，约 15 分钟（RTX 3050 Laptop 4 GB） | 24 epoch 续训，640 px / batch 4 / lr0 0.002 / cos_lr |
| 数据 | 1100 train / 150 val（纯合成台面） | 1600 / 200 + 28 / 8 实拍 |
| 最终 val | mAP50 = 0.9948，mAP50-95 = 0.9781，P = 0.999，R = 0.986 | **mAP50 = 0.995，mAP50-95 = 0.914，P = 0.995，R = 0.997** |

> 踩坑记录：首轮 640 px / batch 16 / workers 2 在 epoch 1 就卡死——机器只有 15.6 GB 内存，dataloader 多进程把内存吃满触发换页（并发进程直接报 `cv2 DLL load failed：页面文件太小`）。改成 576 px / batch 8 / workers 0 后约 25 s/epoch 稳定跑完。**训练和评测不要并发跑。**

---

## 5. 接入方式

`app\core\segment.py` 的 `detect_yolo(img, weights, conf, iou, imgsz)` 输出与经典 `detect()` 完全同构的 `Detection` 列表，`app\core\pipeline.py` 用 `detector` 参数分流，因此识别、结算、前端、`track_id` 缓存全都不用改。

```bat
:: 默认就是 YOLO（阈值与领先幅度跟线上一致）
python app\server.py --detector yolo --threshold 0.65 --margin-min 0.07

:: 想对比经典方案
python app\server.py --detector cv --threshold 0.72 --margin-min 0.07

:: 换自训练权重
python app\server.py --yolo-weights app\models\yolo_product.pt --yolo-conf 0.30
```

检测参数：`conf 0.30`、`IoU 0.55`、`imgsz 640`、最多 15 个框。conf 设低一点交给识别环节判定，避免"检测太严导致漏件"。

---

## 6. 端到端评测（120 张 / 463 件，特征库 = 生产库 28 SKU / 224 条 / 7552 维）

| 检测后端 | 阈值 | 领先幅度 | 准确率 | 串货 | 拒识 | 漏检 |
|---|---|---|---|---|---|---|
| **YOLOv8（线上默认）** | 0.65 | 0.07 | **93.3%** | **0** | 29 | 2 |
| YOLOv8 | 0.55 | 0.07 | 94.0% | 0 | 26 | 2 |
| YOLOv8（旧口径，关 margin） | 0.65 | 0 | 96.5% | 1 | 13 | 2 |
| YOLOv8（旧口径，关 margin） | 0.55 | 0 | 98.7% | 2 | 2 | 2 |
| YOLOv8（旧口径，关 margin） | 0.45 | 0 | 98.9% | 2 | 1 | 2 |
| 经典分割 | 0.72 | 0.07 | 55.9% | 2 | 78 | **124** |

**这张表怎么读**：早期 README 里的 98.1%（454/463、串货 4）是 1408 维特征、无领先幅度判据、23 SKU 时的旧口径，现在换成了 7552 维 + margin 0.07 + 28 SKU，不能再直接对比。加 margin 后 29 件拒识里 24 件是"分数 0.82~0.93 但和次优只差 0.02~0.06"（冰红茶 vs 脉动、蒙牛 vs 安慕希），关掉 margin 立刻回到 98.7% 但出现 2 件串货——这是用准确率换"零串货"的产品选择。真正决定上限的是检测器：同口径下经典分割只有 55.9%、漏检 124 件。

复现（直评生产库，别另建 eval_db）：

```bat
python tools\eval_pipeline.py --detector yolo --db-dir app/data --reuse --threshold 0.65 --margin-min 0.07 ^
  --test-dir dataset\yolo\images\test --meta dataset\yolo\meta.json --save-vis
```

可视化写到 `dataset\_eval_vis\test`（绿框=识别正确，黄框=拒识，红框=串货，蓝框=GT）。

---

## 7. 上真实数据怎么补（20 分钟一条路）

1. 拍 20~30 张真实场景（货架/桌面/手持，含正常遮挡与反光）；
2. 用任意标注工具（labelImg / Label Studio）按单类 `product` 画框，或直接复用系统 `recognize` 的框做伪标注再人工修；
3. 把图放 `dataset\raw_real\images`，标签放 `dataset\raw_real\labels`（YOLO txt 格式），复制进 `dataset\yolo\images\train` 与 `labels\train`；
4. 微调：`python tools\train_yolo.py --epochs 10 --batch 8 --imgsz 576 --workers 0 --name product_det_real --model app\models\yolo_product.pt`（`--model` 传已有权重即为续训）；
5. 用 `eval_pipeline.py --test-dir dataset\raw_real\images` 复测，指标会掉到 80%~90%，那是真实水平的开始。

**答辩口径**：检测指标（v2 mAP50 0.995）和端到端准确率（93.3%、串货 0）都是在自建合成/半合成测试集上的数字，合成集与真实场景有分布差；真实场景预期 85%~92%，靠补拍微调往上抬。主动说这一句，比被追问强。
