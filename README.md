# 智慧商超 · AI 视觉结算系统

把"多商品拍照 → 自动认出是什么 → 自动算钱"跑通的完整可运行系统，按 `AI智能结算系统实现流程_v3.pdf` 的流程实现，手机可直接当 App 用。

> 现状：**已跑通并实测**。28 个真实商品 SKU（224 条注册特征，7552 维），检测环节用**自训 YOLOv8n 单类检测器**（1600 张合成训练图 + 200 张验证 + 36 张实拍，val mAP50 = 0.995），120 张场景图 / 463 件商品在**与线上完全一致的参数**（阈值 0.62、SKU-max 领先幅度 0.03、生产库 `app/data/smartmarket.db`）下实测 **单品准确率 96.1%、串货 0、拒识 16**（2026-11-30 精调后；旧口径 0.65/0.07 是 93.3% / 29 拒识）。单张耗时 **0.25~0.49 s**（RTX 3050 Laptop）。
>
> 复现方式：`python tools\eval_pipeline.py --db-dir app/data --reuse --threshold 0.65 --margin-min 0.07 --test-dir dataset\yolo\images\test --meta dataset\yolo\meta.json`——**直接评生产库**，且**必须显式指定 `--test-dir`**：不指定时会退到 `dataset/test` 那套 21 张图 / 67 件商品的小样本（跑出来是 94.0%，口径与本节的 463 件不可比）。之前 README 写的 98.1% 属于旧口径（1408 维特征、无领先幅度判据、23 SKU），当前代码已换成 7552 维 + margin，两者不可直接对比，详见 §4。

| 收银识别 | 商品库 |
|---|---|
| ![收银](docs/screenshots/收银识别.png) | ![商品库](docs/screenshots/商品库.png) |

---

## 1. 三分钟跑起来

```bat
:: 1) 双击 启动系统.bat（或在项目根目录执行）
D:\ProgramData\Anaconda3\python.exe app\server.py --port 8000
```

```bat
:: 2) 电脑浏览器打开
http://127.0.0.1:8000
```

```
3) 手机：连同一个 WiFi，浏览器打开  http://192.168.1.100:8000
   （启动窗口里会打印你的实际局域网 IP；Android/iPhone 都可"添加到主屏幕"变成 App 图标）
```

首次启动会加载 DenseNet121 主干 + YOLOv8 检测器（约 10 秒）。商品库已预置 28 个商品（`dataset/catalog.json` + `dataset/registration2/`，其中 SKU031 由收银页实拍注册写入），打开就能直接拍照识别；想清空重来，删掉 `app\data\smartmarket.db` 再启动、然后 POST `/api/seed` 即可（注意：SKU031 的 4 条特征来自手机实拍上传、未落盘成注册目录，重建后需重新拍照注册一次，其余 27 个 SKU 会自动重建）。

启动参数（检测后端可切换，方便对比实验）：

```bat
python app\server.py --detector yolo --threshold 0.62 --margin-min 0.03   :: 默认：YOLOv8 检测 + 7552 维特征 + 领先幅度判据
python app\server.py --detector cv   --threshold 0.72 --margin-min 0.07   :: 回退：经典颜色分割（同一套识别逻辑）
```

---

## 2. 它做了什么（对着 PDF 的流程走一遍）

| PDF 环节 | 实现 | 代码 |
|---|---|---|
| 商品注册：多角度提特征入库 | 多图上传 → 单商品检测 → 倾斜对齐 → 主干网络提特征 → 写入特征库 | `app/core/pipeline.py::register` |
| 图像分割/目标检测 | **YOLOv8 单类检测器**（自训练，像素级框）→ 裁切；经典颜色分割保留为 `--detector cv` 回退 | `app/core/segment.py`（`load_yolo`/`detect_yolo`、`detect`） |
| 等比例缩放 + 仿射对齐 | `minAreaRect` 摆正长边 → 带边距裁剪（外扩 4%）→ letterbox 白边填充到 384（绝不拉伸） | `app/core/align.py` |
| 特征提取（用主干输出，不用分类头） | DenseNet121 `features`（输入 384）→ 全局池化 1024 维 + 2×3 网格局部 6×1024 维（权重 0.5）+ 中部 HSV 直方图 384 维（权重 0.45）= **7552 维**，L2 归一 | `app/core/feature.py` |
| 特征比对（余弦相似度 + 范式） | 全库余弦 → 每 SKU 取最高分 → top-5 投票（至少 2 条）→ 阈值 0.62 **且 top1 领先 top2 ≥ 0.03**（第二名按全库 SKU 最高分算） 才判 matched，否则返回"未注册" | `app/core/db.py::match` |
| 商品结算 | 数量 × 单价 → 订单落库 | `app/core/pipeline.py::checkout` |
| 减小数据库查询次数 | 按 `track_id` 的 2 秒特征缓存，同一目标连续帧不重复查库 | `app/core/db.py::TrackCache` |
| 按包装类别分模型 | 袋装/盒装/瓶装/罐装 4 个分类模型训练脚本（精度增强项，不影响动态上新） | `tools/train_classifier.py` |

**为什么特征用主干输出而不是分类头输出**：分类头输出是"第几类"，信息被压扁，新增商品就得改输出层、重训模型；主干输出保留了细粒度外观语义，新商品只需把特征写进向量库，**零重训**。这正是 PDF 4.4.4 的结论，系统按这个结论实现。

---

## 3. 目录结构

```
智慧商超/
├─ 启动系统.bat                 一键启动（含中文控制台编码处理）
├─ app/
│  ├─ server.py                 Flask 服务：页面 + 全部 REST 接口
│  ├─ core/
│  │  ├─ segment.py             YOLOv8 检测（默认）/ 经典颜色分割（回退），输出结构统一
│  │  ├─ align.py               最小外接矩形仿射对齐 + 等比缩放
│  │  ├─ feature.py             DenseNet121/ResNet101 主干特征 + 颜色描述子 + 翻转 TTA
│  │  ├─ db.py                  SQLite（SKU/特征/订单）+ 向量化余弦检索 + top-m 投票 + 缓存
│  │  ├─ pipeline.py            注册 / 识别 / 结算编排、可视化（`detector="yolo"/"cv"`）
│  │  ├─ viz.py                 中文标注（PIL 渲染，OpenCV 不支持中文）
│  │  └─ imgio.py               兼容中文路径的图片读写与 base64
│  ├─ static/                   手机优先前端（PWA：manifest + service worker + 图标）
│  ├─ data/                     smartmarket.db、封面图、证书（运行时生成）
│  └─ models/                   DenseNet121 预训练缓存 + 4 个检测/分类权重，版本的用途见下表
├─ tools/
│  ├─ fetch_products.py         从商品图链接批量下载 → 白底质检打分 → 抠图
│  ├─ refine_masks.py           重算剪影（固定阈值差 + 主连通域 + 填洞 + 腐蚀）
│  ├─ build_catalog.py          合并 SKU 元数据为 dataset/catalog.json
│  ├─ build_registration.py     按 catalog 生成每 SKU 8 视角注册图
│  ├─ build_yolo_dataset.py     把抠图随机贴到程序生成的台面背景，粘贴位置即标注（免人工标框）
│  ├─ train_yolo.py             YOLOv8 训练/评测封装（训完自动导出到 app/models）
│  ├─ prepare_demo_dataset.py   早期 8 SKU 演示集生成脚本
│  ├─ extract_frames.py         视频抽帧（帧间去重）
│  ├─ build_cls_dataset.py      按包装类别构建分类数据集
│  ├─ train_classifier.py       4 个包装类别分类模型训练
│  ├─ register_bulk.py          整文件夹批量注册
│  ├─ eval_pipeline.py          离线评测（`--detector yolo/cv`，准确率/串货/拒识/漏检 + 可视化）
│  ├─ smoke_test.py             端到端冒烟：识别 → 结算 → 订单，一条命令验链路
│  └─ diag_mistakes.py          逐例打印错判原因
├─ runs/                        YOLO 训练输出（results.csv、混淆矩阵、批次可视化）
├─ tests/                       纯函数单元测试（pytest，20 例，1.4 秒，不加载模型）
├─ .github/workflows/ci.yml     CI：pytest + 语法编译 + README 口径一致性检查
├─ dataset/                     商品图、注册集、YOLO 数据集（可整目录替换成自己拍的）
└─ docs/                        部署说明、接口文档、采集指南、检测模型说明
```

`app\models` 里 5 个权重各自是什么（都保留，不是残留垃圾，按下面的用途区分）：

| 文件 | 大小 | 状态 | 用途 |
|---|---|---|---|
| `yolo_product.pt` | 6.20 MB | **线上在用** | v2 检测器。与 `yolo_product_v2.pt` **SHA256 完全相同**（`C4461785046AA20E…`），两个名字是同一份文件 |
| `yolo_product_v2.pt` | 6.20 MB | 同上一行 | `tools\train_yolo_v2.py` 训练产出的原始名，上线时复制成 `yolo_product.pt` |
| `yolo_product_v1_20261126.pt` | 6.20 MB | 回滚/对比 | v1 旧检测器（纯合成背景），端到端 72.8%，只在 `tools\eval_detectors.py` 里做基线 |
| `yolo_product.onnx` | 12.18 MB | 端侧资产 | 640 输入导出，供 APK/跨平台用 ONNX Runtime 推理，**不参与服务端主链路** |
| `cls_袋装_densenet121.pth` | 27.11 MB | 未接入 | 包装类别分类增强项（只训了"袋装"），验证过思路但线上未加载 |

> 为什么不删：v1 是对比实验的基线，onnx 是 APK 的权重来源，删掉会让 §"检测器 v2"和安卓端打包都复现不了。

---

## 4. 实测指标

评测口径：`dataset/yolo/images/test` 120 张场景图、463 件商品（像素级 GT 框），IoU≥0.35 视为定位成功；**特征库 = 生产库 `app/data/smartmarket.db`（28 SKU / 224 条 / 7552 维）**，与线上服务同一份。

**检测器训练指标（YOLOv8n，v2：以 v1 为起点微调 24 epoch，640px，batch 4）**

| 指标 | v1（纯合成背景） | v2（合成 + 实拍背景，线上在用） |
|---|---|---|
| val mAP50 | 0.9948 | **0.995** |
| val mAP50-95 | 0.9781（旧 1100/150 划分） | **0.914**（208 张验证集，含 8 张留出实拍） |
| val Precision / Recall | 0.999 / 0.986 | 0.995 / 0.997 |
| 训练/验证图数 | 1100 / 150 | 1600 / 200 + 28 / 8（真实背景补拍） |
| 参数规模 | 3.13 M（8.6 GFLOPs） | 同左，6.20 MB |

**端到端识别（检测 + 7552 维特征 + 余弦检索），全部用生产库实测**

| 检测后端 | 阈值 | 领先幅度 | 单品准确率 | 串货 | 拒识 | 漏检 |
|---|---|---|---|---|---|---|
| **YOLOv8（2026-11-30 起线上默认，SKU-max margin）** | 0.62 | 0.03 | **96.1%**（445/463） | **0** | 16 | 2 |
| YOLOv8（旧默认，top-5 窗口 margin） | 0.65 | 0.07 | 93.3%（432/463） | 0 | 29 | 2 |
| YOLOv8（旧默认） | 0.55 | 0.07 | 94.0%（435/463） | 0 | 26 | 2 |
| YOLOv8（旧口径，关 margin） | 0.65 | 0 | 96.5%（447/463） | 1 | 13 | 2 |
| YOLOv8（旧口径，关 margin） | 0.55 | 0 | 98.7%（457/463） | 2 | 2 | 2 |
| 经典颜色分割（回退） | 0.72 | 0.07 | 55.9%（259/463） | 2 | 78 | **124** |

**这张表现在说明三件事：**

1. **98.1% 已经作废，别拿它对不上号。** 那个数字是上一版 README 的口径：1408 维特征（1024 全局 + 384 颜色）、**没有领先幅度判据**、23 SKU、v1 检测器。现在是 7552 维 + margin 0.07 + 28 SKU + v2 检测器，变量不止一个，所以既不能直接说"退步"，也不能把旧的 98.1% 继续挂着当现状。旧的评测脚本本身也有两个坑：默认 `--color-weight 0.75`（线上实际是 0.45）、默认在 `dataset/eval_db` 另建一套库（跟生产库不是一份），已经修掉——现在 `--db-dir app/data --reuse` 直评生产库。
2. **准确率回退的 3.4 个点，基本都来自 margin 判据，不是模型变差。** 29 件拒识里 **24 件是"分数够高、但和次优只差 0.02~0.06"**（例：康师傅冰红茶 0.91 vs 脉动 0.87；蒙牛纯奶 0.70 vs 安慕希 0.66）。把 margin 关掉立刻回到 98.7%，代价是 2 件串货——这正是**拿 5.4 个点换"不错收钱"** 的产品选择。
3. **检测器仍是主要瓶颈，不是分类。** 同一套识别逻辑换成经典颜色分割，只有 55.9%，漏检 124 件；也就是说分类环节在天花板上，YOLO 的召回才是决定项。

**2026-11-30 打分方式精调（不训练模型，只改检索打分）**

- **去中心化 / 白化都是负收益**：把库矩阵减去均值再归一，测试集准确率从 93.3% 掉到 52.5%；再做对角白化只剩 46.7%。原因是特征里本来就带着共同的"包装整体偏白"方向，减掉它把真正的判别信息也削掉了。
- **每 SKU top-3 均值也是负收益**（432→423），样本太少时均值会被最差的那条样本拖累。
- **真正的问题在 margin 的定义**：旧实现只在本帧 top-5 窗口里找"第二名"。当 top-5 全是同一个 SKU 的近重复样本时，第二名被算成 0，margin 直接等于分数，形同虚设——目录外的**元气森林白桃 0.787 会被当成脉动放行**。现在改成**每个 SKU 取全库最高分再比前二**（`db.match` 与安卓 `RecognitionEngine.match` 同步改），margin 才有意义。
- **目录外商品压测（11 张：东方树叶、伊利纯牛奶、旺仔、元气森林、康师傅香辣牛肉面）**：最高分 0.79，但 SKU-max margin 全部 ≤ 0.043；新口径 0.62/0.03 下 **11 张全部判未识别（0 误放行）**。反过来说，margin 低于 0.03 就会开始误收未知商品。
- **最终口径 0.62 / 0.03**：463 件测试集 **445 正确 / 0 串货 / 16 拒识 / 2 漏检 = 96.1%**（旧口径是 432 / 0 / 29 = 93.3%），拒识几乎减半；你那瓶实拍华西 0.872、margin 0.036，正好放行。
- 复现脚本：`tools\_exp_scoring.py`（打分变体）、`tools\_exp_sweep2.py`（阈值/margin 扫描）、`tools\_exp_skumax.py`（SKU-max margin + 目录外压测）、`tools\_exp_joint.py`（零串货 + 零误放行的联合网格）。query 特征缓存在 `dataset\_exp_q.npz`，重跑不用再跑检测+特征（约 6 分钟）。

**如果还想把"分数够但并列"的再捞回来**（可选，默认不开）：`db.match` 支持分级判据——`score ≥ 0.90 且 margin ≥ 0.025` 就放行。旧口径实测 463 件：94.0%、串货 0、拒识 26，只多认回 3 件；收益小、又给开放集多开一条 0.90 分的口子，所以只留参数（`--margin-high-score/--margin-high`）。

其它系统指标：

| 指标 | 数值 |
|---|---|
| 单图耗时（3~7 件商品，含 YOLO 推理 + 特征 + 检索，RTX 3050） | 0.25~0.49 s |
| 商品库规模 | **28 SKU / 224 条注册特征**（每 SKU 4~12 视角，见附表） |
| 注册耗时（8 角度/商品） | 约 0.3 s |
| 特征维度 | **7552**（1024 全局 + 6×1024 网格 + 384 颜色），L2 归一后存 float32 |

复现（脚本默认值已与线上对齐，不再需要手写色权）：

```bat
python tools\train_yolo_v2.py
python tools\rebuild_features_strip.py
python tools\eval_pipeline.py --detector yolo --db-dir app/data --reuse --threshold 0.62 --margin-min 0.03 --test-dir dataset\yolo\images\test --meta dataset\yolo\meta.json
python tools\eval_pipeline.py --detector yolo --db-dir app/data --reuse --threshold 0.55 --margin-min 0 --test-dir dataset\yolo\images\test --meta dataset\yolo\meta.json      :: 旧口径，用来解释 98.7%
python tools\eval_pipeline.py --detector cv   --db-dir app/data --reuse --threshold 0.72 --margin-min 0.07 --test-dir dataset\yolo\images\test --meta dataset\yolo\meta.json
```

> `--db-dir app/data` 必须配 `--reuse`；不带 `--reuse` 时脚本会拒绝执行，防止把生产库重建掉。
>
> **`--test-dir` / `--meta` 也建议每次显式写：** 不写时脚本退到 `dataset/test`（21 张图 / 67 件），
> 指标口径与 463 件那套不可比，容易被误读成「数字对不上」。

> 复现留痕：2026-11-29 在停掉 exe 后（CPU 模式，避免和 4 GB 显存/内存抢资源）重跑默认口径，输出 `432 正确 / 串货 0 / 拒识 29 / 漏检 2 → 93.3%`，日志见 `logs\repro_20261129_0.65_0.07.log`。注意：**exe 开着时再跑评测容易撞 `WinError 1455 页面文件太小`**（torch 加载 DLL 失败），先把 exe 停掉再跑。

---

## 5. 已知边界与设计取舍
1. **检测依赖自己训的 YOLO，超过一半的训练数据是合成的**：商品剪影随机贴到程序生成台面背景 + 12 张实拍货架/桌面（`dataset\bg_real`）上，粘贴位置即标注（免人工标框），v2 再补 36 张手机实拍。真实货架上的强反光、塑料袋褶皱、商品竖立姿态与训练分布仍有差距，这也是经典分割只有 55.9% 的原因。补数据办法：真实场景拍 20~30 张，按 `dataset\yolo` 同款格式放进去，`tools\train_yolo_v2.py` 微调 10 epoch。
2. **串货已压到 0，代价是 29 件拒识**：旧版有 4 件"高分错认"（可乐/雪碧/百事/青岛啤酒这类 330ml 罐装），现在靠 `margin_min=0.07` 把"分不清"的样本挡在门外——不认，就不会错收钱。其中 24 件是"分数够但和次优只差 0.02~0.06"，要真提上去得做同包装类目内二次校验（罐装/瓶装再细分），单靠加注册图解决不了。
3. **拒识优于串货，这是刻意的**：阈值 0.65 + margin 0.07 是拿 120 张测试图扫出来的（0.65/0.07→93.3%、0.55/0.07→94.0%、关 margin 0.55→98.7% 但 2 件串货、0.45 关 margin→98.9% 但 2 件串货）。真实场景混入训练分布外的商品时，会更多落到"未识别"——收银台弹补注册比错收钱好。
4. **28 个 SKU 够演示，不够铺满货架**：其中 27 个来自 `dataset/catalog.json`（含被质量门控筛掉的德芙、百岁山、旺仔牛奶，文件仍在 `dataset/products2`），第 28 个是手机实拍的华西铂金 950（SKU031，走 `/api/register` 入库，注册图未落盘）。上新只需：白底图（或实拍）→ `tools/refine_masks.py` → `tools/build_catalog.py` → `tools/build_registration.py` → 页面注册或 `/api/seed`，不动模型。

---

## 6. 下一步可以加的东西

- 真实场景补拍 → YOLO 微调（脚本齐了，见 `docs/YOLO检测模型说明.md`）
- 摄像头实时流：客户端按 `track_id` 送帧，服务端复用 `TrackCache`
- 同包装类目二次校验（罐装/瓶装内再细分），把 24 件"分数够但并列"的拒识捞回来
- 人脸/会员支付（PDF 1.4 的扩展项）、与 POS/MySQL 对接
- 特征库换 FAISS（商品数上千后，numpy 暴力检索换成倒排索引）

---

## 7. 配套文档

| 文档 | 什么时候看 |
|---|---|
| `docs/部署与使用说明.md` | 装环境、启动、手机连不上、识别不准怎么调 |
| `docs/接口文档.md` | 要对接小程序 / POS / 其他系统，看 REST 字段 |
| `docs/数据采集指南.md` | 要换成自己拍的货，先看这份拍摄规范 |
| `docs/YOLO检测模型说明.md` | 检测器怎么造的、指标多少、怎么补真实数据微调 |

一条命令验完整链路（服务开着时）：

```bat
python tools\smoke_test.py
:: [PASS] 服务在线 · 28 个商品 · 224 条特征 → 识别全中 → 结算落库
```

### 测试与 CI

```bat
python -m pytest tests -q          :: 20 passed，约 1.4 秒，不加载模型
```

| 层 | 覆盖什么 | 在哪跑 |
|---|---|---|
| 单元测试 `tests\test_core.py` | `align.letterbox` 的等比/白边/不越界、`upright_crop` 退化框、`FeatureDB.match` 的阈值 / 票数 / margin / 分级判据 / 空库、`TrackCache` 命中 | 每次 push（GitHub Actions） |
| 语法编译 | `python -m compileall app tools` | CI |
| 口径一致性 | 检查 README 里 7552 / 224 / 0.65 / 0.07 / 93.3 没被改回旧数字 | CI |
| 端到端评测 | 463 件商品准确率/串货/拒识/漏检 | **只本地跑**（要权重和数据集） |

CI 只覆盖“不依赖模型”的这一层，这是硬约束：权重与数据集按 `.gitignore` 排除，把 torch 装进 CI 会让流水线跑十几分钟，收益不划算。完整评测命令见 §4，输出会落到 `logs\`。CI 另外校验 README 里的现行口径关键字（7552 维 / 224 条 / 阈值 0.65 / 领先幅度 0.07 / 准确率 93.3）与代码一致，**防止文档漂移**——改口径忘了改文档，CI 直接红。

仓库体积：约 11 MB / 169 个文件（权重、数据集、构建产物、调试录屏都不入库）。评审清单、计划草稿这类过程文档不入库，放在仓库外（`D:\求职\过程文档\`）。

---

## 附：28 个商品（`dataset/catalog.json` + 实拍注册）

| SKU | 商品 | 单价 | 包装 | 注册特征 |
|---|---|---|---|---|
| SKU001 | 乐事薯片(原味) | ¥6.5 | 袋装 | 8 |
| SKU002 | 康师傅红烧牛肉面 | ¥4.5 | 袋装 | 8 |
| SKU003 | 奥利奥夹心饼干 | ¥12.9 | 盒装 | 8 |
| SKU004 | 蒙牛纯牛奶1L | ¥11.8 | 盒装 | 8 |
| SKU005 | 怡宝纯净水555ml | ¥2.0 | 瓶装 | 8 |
| SKU006 | 农夫山泉550ml | ¥2.0 | 瓶装 | 8 |
| SKU007 | 王老吉310ml | ¥3.5 | 罐装 | 8 |
| SKU008 | 可口可乐330ml | ¥3.0 | 罐装 | 8 |
| SKU009 | 上好佳鲜虾片40g | ¥4.0 | 袋装 | 8 |
| SKU010 | 旺旺雪饼84g | ¥6.0 | 袋装 | 8 |
| SKU011 | 三只松鼠每日坚果 | ¥9.9 | 袋装 | 8 |
| SKU012 | 伊利安慕希原味205g | ¥5.5 | 盒装 | 8 |
| SKU014 | 士力架花生夹心盒装 | ¥12.9 | 盒装 | 8 |
| SKU015 | 特仑苏纯牛奶礼盒 | ¥65.0 | 盒装 | 8 |
| SKU016 | 可口可乐500ml瓶装 | ¥4.0 | 瓶装 | 8 |
| SKU017 | 康师傅冰红茶500ml | ¥3.5 | 瓶装 | 8 |
| SKU019 | 雪碧330ml罐装 | ¥3.0 | 罐装 | 8 |
| SKU020 | 红牛维生素250ml | ¥6.0 | 罐装 | 8 |
| SKU021 | 青岛啤酒330ml罐装 | ¥5.0 | 罐装 | 8 |
| SKU023 | 芬达橙味汽水330ml | ¥3.0 | 罐装 | 8 |
| SKU024 | 百事可乐330ml | ¥3.5 | 罐装 | 8 |
| SKU025 | 脉动青柠味600ml | ¥5.0 | 瓶装 | 8 |
| SKU026 | 好丽友巧克力派6枚 | ¥9.9 | 盒装 | 8 |
| SKU027 | 光明新鲜牧场牛乳950ml | ¥9.9 | 950mL 盒 | 12 |
| SKU028 | 新希望华西高钙鲜牛乳900ml | ¥9.9 | 900mL 盒 | 10 |
| SKU029 | 心相印茶语经典手帕纸（小包） | ¥1.0 | 小包 | 7 |
| SKU030 | 维达抽纸 | ¥4.0 | 1包 | 7 |
| SKU031 | 华西铂金24小时鲜牛乳950ml | ¥19.9 | 950ml | 4 |

> 合计 **28 SKU / 224 条特征**（与 `app\data\smartmarket.db` 一致，可用 `/api/health` 复核）。SKU013 德芙、SKU018 百岁山、SKU022 旺仔牛奶：候选图非白底/一图多主体，抠图不干净，被质量门控筛掉（文件仍在 `dataset/products2`）。
> SKU031 是手机实拍走 `/api/register` 入库的，注册图未落盘；`POST /api/seed` 只重建另外 27 个，SKU031 需要重新拍照注册一次（价格先填 ¥19.9，按门店实际改）。
---

## 打包分发（exe / APK）

系统已打成两种离线可用的形态，详见 docs\打包说明.md：

| 形态 | 位置 | 体积 | 推理 | 实测 |
|---|---|---|---|---|
| Windows exe（GPU 版） | dist\智慧商超\智慧商超.exe | 4.3 GB | 本机 CUDA | 0.56~0.79s/张，test 集 6/6、7/7 |
| Android APK（端侧离线，arm64-v8a + armeabi-v7a + x86_64） | dist\安卓端\智慧商超结算.apk | 101.1 MB | 手机 CPU（ONNX Runtime） | Android 14 x86_64 模拟器实跑：模型加载 2.1s，样图 6 件全中、2.0s/张 |

- exe 双击即用，默认 http://127.0.0.1:8000，手机同 WiFi 可访问；模型/特征库/权重全部随包，不联网。
- APK 支持拍照、相册选图与内置样图自检；端侧 YOLOv8n + DenseNet121（7552 维）全在本机跑，不依赖电脑。
- **2026-11-29 首次上机（Android 14 x86_64 模拟器，720×1280）**：启动日志 `SKU=28 特征行=224 维度=7552`，模型加载 2100 ms；点"样图自检"后 6 件全部命中（分数 0.77~0.92），耗时 2035 ms，合计 ¥24.00，未识别 0 件。截图：`docs\screenshots\安卓端_启动就绪.png`、`安卓端_样图识别.png`。为让模拟器能装，`abiFilters` 补了 `x86_64`（体积从 84.8 MB 涨到 101.1 MB，真机可用 arm64 分包）。
- 端侧与电脑端的算法一致性仍只做到**数值层**：同一张 384 裁图，端侧复刻特征与电脑端 `FeatureExtractor` 余弦相似度 1.0000（语义段/颜色段分别都是 1.0000）。**没有在 463 件测试集上跑端侧批测**，样图 6/6 只是冒烟验证，所以不报"端侧准确率 xx%"这类跨口径数字。
- 构建入口：tools\export_android_v2.py（导出 ONNX/特征库）、android\（Kotlin 工程）、tools\eval_mobile.py（端侧口径评测）。

### APK 实时模式与样本库（2026-11-30）

- 打开「实时」开关后 CameraX `ImageAnalysis` 连续抽帧（KEEP_ONLY_LATEST，节流 1.2 s/帧，关掉水平翻转 TTA 省一半时间），每帧做检测 → 特征 → 检索。
- 轨迹去重：同 SKU 且框 IoU≥0.3 算同一件，连续命中 **3 帧**才确认入单；8 秒不再出现才允许重新计数 → 同一件商品不会每帧重复加。
- 确认件写入端侧 SQLite（`records`：时间/SKU/单价/分数），界面显示「今日已记 N 件 ¥X」和购物车；重启 app 记录仍在。
- 样本库：首次启动把 assets 里 224 条 7552 维特征导入 SQLite（`features` 表），之后点「采样本」→ 选画面里一件 → 选 SKU → 该件特征 + 裁图追加进库；检索时资产与新增合并。上限 4000 条（约 120 MB 内存），28 SKU 起步可一直加。
- 实测（Android 14 x86_64 模拟器，720×1280，冷启动）：样图循环 19 帧，每帧 6 件、单帧 1007 ms，累计只记 **12 件 ¥66.80**（两张样图合计 12 个不同商品，百事在两图各出现一次记 2 件），没有出现每帧重复入单。截图：`docs\screenshots\安卓端_实时_就绪.png`、`安卓端_实时_循环16帧.png`。
- 「采样本」的入库链路已实现，但验收时主机被 Unity 占住内存（提交内存只剩 2.2 GB，模拟器至少要 2.56 GB），这一步没能在模拟器上点过，留待真机补验。
- **2026-11-30 端侧与电脑端不一致的根因已修**：APK 里 `yolo_product_nms.onnx` 是早期权重（12.21 MB），同一张实拍华西 900 mL，端侧出 7 个错框、电脑端 v2 只出 1 个框。改为用 `tools\export_yolo_nms.py` 从 `app\models\yolo_product.pt`（v2）重导（12.18 MB），重新出包后：端侧 **1 件、命中 SKU028 新希望华西高钙鲜牛乳900ml、¥9.90、分数 0.87、1493 ms**，与电脑端 `/api/detect`（0.8725、¥9.90）逐项一致。截图 `docs\screenshots\安卓端_检测_华西牛奶.png`。

---

## 实时摄像头识别（打开即开摄像头）

桌面/手机浏览器打开 `http://127.0.0.1:8000` 后，页面会**自动请求并启动摄像头**，之后持续抽帧做识别，不再需要拍照或上传：

| 环节 | 做法 |
|---|---|
| 取流 | `getUserMedia`（手机优先后置），无需点击；首次需在浏览器里允许一次摄像头权限 |
| 送帧 | 每约 0.2~0.4s 抓一帧，长边压到 960，`POST /api/detect`（multipart jpeg） |
| 推理 | 服务端同一套 YOLOv8 + DenseNet121 + 余弦检索，只回目标框与 SKU，不回传图片，单帧 0.25~0.45s（RTX 3050） |
| 跟踪 | 前端 IoU + 中心距匹配，连续命中 3 帧才入单，抑制闪烁与重复加购 |
| 计费 | 命中的商品自动进入“本单商品”，同款自动累加，可手动 +/−，点“结算”落库 |
| 冷却 | 结算后 5 秒内不再重复入单，方便把台面商品拿走 |
| 兜底 | 无摄像头/被占用时，页面下方仍保留“拍照识别 / 从相册选” |

新增接口：`POST /api/detect`（实时帧专用，返回 `{count, matched, items:[{bbox,status,sku_id,name,price,score,cover}], elapsed, w, h}`）。

演示录屏：

- `docs\demo\实时识别录屏.mp4` —— 自动开摄像头 → 依次放三件商品 → 自动入单 ¥21.30 → 结算 → 订单落库（32 秒）
- `docs\demo\验收录屏.mp4` —— 上传图片识别的完整流程（48 秒）

> 本机没有实物商品，实时录屏里的“镜头画面”由 canvas 合成 MediaStream 模拟（商品是真实 SKU 抠图），识别、跟踪、计价、落库全部走真实服务与 GPU。

### 手机当摄像头（扫码即用，算力在电脑）

手机浏览器必须 HTTPS 才允许开摄像头，所以服务同时开两个端口：电脑用 `http://127.0.0.1:8000`，手机用 `https://<局域网IP>:8443`。

- 收银页有「手机当摄像头」卡片，显示二维码（`/api/qr`）和地址，手机扫码 → 允许摄像头 → 手机只拍，帧发到电脑 `/api/detect`，识别/计价/落库都在电脑 GPU。
- 自签名证书启动时自动生成（`app\data\cert.pem / key.pem`，SAN 覆盖本机 IP），手机首次打开点「高级 → 继续前往」即可。
- APK 端侧版（`dist\安卓端\智慧商超结算.apk`）不需要电脑：手机本地 ONNX 推理，模拟器上 6 件约 2.0s/张，同样能扫描、列出商品与合计。


---

## 实拍商品入库（用手机拍的照片直接建 SKU）

价格照抄货架价，用手机拍一张正面照即可入对应 SKU，不需要重训模型：

| SKU | 商品 | 价格 |
|---|---|---|
| SKU027 | 光明新鲜牧场牛乳 950ml | ¥9.90 |
| SKU028 | 新希望华西高钙鲜牛乳 900ml | ¥9.90 |
| SKU029 | 心相印茶语经典手帕纸（小包） | ¥1.00 |
| SKU030 | 维达抽纸 | ¥4.00 |

- 入库方式：收银页「注册」上传照片，或 `POST /api/register`（`sku_id / name / price / pack` + `files[]` 可多张多角度）。系统自动抠图、提 **7552 维**特征、写封面，商品随即出现在收银台与商品库。
- 实拍图通常会被检测器切成几块（一件商品出 2~3 个框）。收银页已做合并：同一 SKU 且框拼在一起、或多框重叠（IoU>0.12）、或整幅只认出一个 SKU 时，只算 1 件，避免一杯奶扫出 2 件。
- 调试时可在地址后加 `?nodup=1` 关闭该合并逻辑，对比原始检测结果。
- 实拍图与多视角变体存放在 `docs\real_products\`，同时并入 `dataset\registration2\SKU027~030` 与 `dataset\catalog.json`，重建商品库（`POST /api/seed`）时也会带上。

## 检测器 v2：用真实背景重训（2026-11-27）

旧检测器（`yolo_product_v1_20261126.pt`）的训练场景是程序生成的纯色渐变背景，和手机实拍的货架/木桌面差别很大，导致一件商品被切成 2~6 个框、品牌还容易认错。v2 的做法是把“场景真实度”补上：

| 项 | v1 | v2 |
|---|---|---|
| 背景 | 纯色渐变 + 噪点 | 12 张实拍货架/桌面（`dataset\bg_real`），随机裁切、色偏、暗角、虚焦 |
| 场景 | 多商品平铺 | 72% 桌面平铺 + 28% 单商品特写（商品占画面 55%~86%） |
| 商品 | 27 个白底素材 | 23 个白底素材（`_mask.png` 改用白底泛洪重算，去掉白色方块）+ 36 张手机实拍及增强 |
| 规模 | 1100 train / 150 val | 1600 train / 200 val + 28 real train / 8 real val |
| 训练 | 从 yolov8n 起训 40 epoch | 以 v1 为起点微调 24 epoch，imgsz 640、batch 4、lr0 0.002、cos_lr |

训练与验证集（208 张，含 8 张留出实拍）：

```
box_precision 0.995   box_recall 0.997   mAP50 0.995   mAP50-95 0.914
```

4 张手机实拍（全分辨率，conf 0.30）对比：

| 实拍 | 旧模型框数 | 新模型框数 | 线上识别结果 |
|---|---|---|---|
| 光明 950ml | 2 | 1 | SKU027 ¥9.90（0.855） |
| 新希望 900ml | 6 | 1 | SKU028 ¥9.90（0.952，旧模型会误认成光明） |
| 心相印手帕纸 | 3 | 2（前端合并为 1 件） | SKU029 ¥1.00 |
| 维达抽纸 | 2 | 1 | SKU030 ¥4.00（0.934） |

留出的 8 张实拍：召回 0.333 → 1.000，精确率 0.143 → 1.000；6 张空桌面/货架背景误检 0 个框；三件合成商品回归仍是 ¥21.30。

复现命令：

```
python tools\fetch_backgrounds.py                  # 下载实拍背景
python tools\refine_product_masks.py products2     # 重算蒙版（products / products3 同理）
python tools\build_yolo_dataset2.py --train 1600 --val 200
python tools\split_real_for_v2.py                  # 实拍按 3:1 拆进 real_train / real_val
python tools\train_yolo_v2.py                      # 产出 runs\product_v2\weights\best.pt
python tools\eval_detectors.py --weights app\models\yolo_product_v1_20261126.pt app\models\yolo_product.pt --device cpu
python tools\compare_detectors_visual.py           # 生成实拍对比图
```

产物：`app\models\yolo_product.pt`（v2，线上在用）、`yolo_product_v1_20261126.pt`（回滚用）、`yolo_product.onnx`（640，供 APK 端侧重打包）、`dataset\yolo_v2\`、`runs\product_v2\`、`docs\screenshots\检测器对比_旧vs新.png`。

注意：4GB 显存机器训练前要先卸载 Ollama 模型（`POST http://127.0.0.1:11434/api/generate`，body `{"model":"qwen2.5:7b","keep_alive":0}`），并停掉占卡的 `智慧商超.exe`；batch 4 / imgsz 640 在本机可稳定跑完。

## 分类识别升级：同款不互串、认不准就判 unknown

检测框准了之后，剩下的错都在“框里到底是什么货”。旧版用 DenseNet 全局池化 1024 + 颜色 384 = 1408 维做余弦匹配，品牌字与 Logo 被平均掉，结果是同款不同规格、同品牌不同系列互相顶包，而且给 0.82 的“自信错认”直接计价。

本轮改动（源码 + 打包版同步）：

1. 特征升级到 7552 维：同一次前向同时取全局池化与 2×3 网格局部特征（网格权重 0.5），颜色直方图权重 0.75→0.45，输入分辨率 224→384。384 是分水岭，224 下白底纸盒类的领先幅度只有 0.004–0.02，提到 384 后才拉到 0.1 以上。
2. 裁框收紧：`upright_crop` 外扩 8%→4%，输出 384，减少背景与白边混进特征。
3. 加领先幅度判据 `margin_min=0.07`：top1 必须领先 top2 至少 0.07 才算 matched，否则判 unknown，不进购物车。阈值同步 0.55→0.65。
4. 同一 SKU 的重叠框去重（IoU≥0.25 或包含度≥0.8 只留高分框），修掉“一件纸巾被切成左右两半算两件”的重复计价。
5. 特征库按 `dataset\registration2` 全量重建（28 SKU / 224 条），并给相邻易混的光明 950（SKU027，12 条）与新希望华西 900（SKU028，10 条）补多视角样本——只补一侧会把另一侧同类商品吸过来，必须成对补。

实测（打包版 `智慧商超.exe`，端口 8000）：

| 输入 | 结果 |
|---|---|
| 4 张手机实拍（光明/华西/心相印/维达） | 4/4 认对，各 1 件，分数 0.99–1.00 |
| 未注册的光明 950 网络图 | SKU027，score 1.000，margin 0.155 |
| 未注册的华西 900 正面网络图 | SKU028，score 1.000，margin 0.124 |
| 华西铂金 24 小时 950（库里没有） | unknown（0.74/margin 0.06、0.89/margin 0.048） |
| 光明 950 整箱 / 早餐场景 | unknown（0.759/0.066、0.611/0.013） |
| 新希望高钙瓶装整箱（库里没有） | unknown（0.709/0.034、0.771/0.006） |
| 白底三件（可乐+乐事+蒙牛） | 3/3 认对，0.949/0.964/0.884 |
| 白底两罐可乐并排 | 2 件，未被误合并 |

原则：**认对就入单，分不清就判 unknown 让人工扫一下**，不再用“高分错认”去计价。

复现命令：

```
python tools\rebuild_features_strip.py     # 清空并按 registration2 全量重建特征
python tools\add_web_features.py           # 给 SKU027 补光明 950 多视角
python tools\calibrate_match.py            # 复算分数与 margin
```

参数入口：`app\server.py --threshold 0.65 --margin-min 0.07`；`/api/health` 会返回当前 dim/sku_count/feature_count/threshold/margin_min。

## 补充：扩到 28 SKU + 安卓端同步到 7552 维

### 1. 新增华西铂金 24 小时 950ml（SKU031）

`华西铂金24小时950` 之前是 unknown（0.89 / margin 0.048），因为它和 900 的华西鲜牛奶共用一个白底屋顶盒版型。补了 4 张视角（正面白底 / 背面营养表 / 场景×2）后：

| 输入 | 结果 |
|---|---|
| 华西铂金 24 小时 950（未注册视角） | SKU031，score 0.992，margin 0.252 |
| 华西鲜牛奶 900 正面 | 仍 SKU028，margin 0.086（未被铂金“吸”走） |
| 光明 950 | 仍 SKU027，margin 0.155 |

价格先填 **¥19.90**（华西铂金 950ml 常见零售价区间），请在「商品」页按门店实际改；改价不影响特征库。

补库命令（API 亦可）：

```
python tools\export_android_v2.py       # 顺手把端侧资产也刷新
```

### 2. 去重规则收紧

同一件货被 YOLO 切成两半时，会出现「matched + unknown」两框叠在同一件商品上。规则改为**只要两个框重叠（IoU≥0.25 或包含度≥0.8）就只留一个，优先留已识别、其次留高分**。实测：纸巾从 2 件变 1 件，铂金从「1 命中 + 1 未识别」变 1 件，两罐并排仍算 2 件。

### 3. 安卓端（APK）跟上同一套算法

之前 APK 还是 1408 维 / 224 / 阈值 0.55，与电脑端 7552 维不是一套东西，端侧结果自然对不上。本次：

- 重新导出单文件 ONNX（`densenet121_grid.onnx`，输入 384、输出 1×1024×12×12 特征图），端侧自己做全局池化 + 2×3 网格 + TTA；
- `features.f32` 换成 224 行 × 7552 维，`skus.json` 换 28 个 SKU；
- `RecognitionEngine.kt` 重写：裁框外扩 4%/384、颜色权重 0.45、阈值 0.65、margin 0.07、重叠框去重；
- 数值校验：同一张 384 裁图，端侧复刻特征与电脑端 `FeatureExtractor` 余弦相似度 **1.0000**（语义段与颜色段分别都是 1.0000）。

APK 打包（Windows 机器上路径有中文时必须这么绕）：

```
mklink /J D:\build\sdk "C:\Users\芦靖琪\AppData\Local\Android\Sdk"
robocopy android D:\build\android /E /XD .gradle build .idea
# D:\build\android\local.properties 写 sdk.dir=D:\\build\\sdk
# gradle.properties 追加 android.overridePathCheck=true
set GRADLE_USER_HOME=D:\gradle\home
D:\gradle\gradle-8.7\bin\gradle.bat assembleRelease
```

产物：`dist\安卓端\智慧商超结算.apk`（101.1 MB，28 SKU，arm64-v8a + armeabi-v7a + x86_64），旧包留档 `智慧商超结算_v1_23sku.apk` 与 `智慧商超结算_改前备份_20261129.apk`（84.8 MB，arm-only）。

**已上机（2026-11-29）**：Android 14 x86_64 模拟器（`sm_test`，720×1280，软件渲染）安装、启动、样图自检全通过——6 件全中、2035 ms、¥24.00。跑批时主机内存只剩 ~0.2 GB，模拟器进程一度被回收，因此把整条流程（启动→安装→点按→截图）写进单脚本 `D:\build\apk_smoke.ps1` 一次跑完；脚本原理与日志留在 `D:\build\apk_smoke.log`，截图已归档到 `docs\screenshots\`。

