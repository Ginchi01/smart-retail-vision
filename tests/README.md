# tests

纯函数单元测试：不加载模型、不依赖数据集，**20 例，1.4 秒内跑完**。

```bash
python -m pytest tests -q     # 20 passed
```

覆盖范围：

| 模块 | 断言 |
|---|---|
| `align.letterbox` | 输出尺寸、等比不拉伸（多种长宽比参数化）、白边、不放大越界 |
| `align.upright_crop` | 旋转四边形返回 384²、退化框返回 `None` |
| `align.crop_by_bbox` | 负坐标/越界裁剪不绕回 |
| `FeatureDB.match` | 维度不匹配报错、低于阈值拒识、单票不命中、同 SKU 多票、margin 阻断并列、关 margin 即命中、分级 margin、L2 尺度不变、空库、删 SKU |
| `TrackCache` | TTL 内命中 / 过期失效 |

## 为什么 CI 只跑这一层

模型权重与数据集按 `.gitignore` 排除（体积原因），CI 里装 torch 会让流水线跑十几分钟且拿不到权重，所以不跑端到端评测。完整评测在本地执行：

```bash
python tools\eval_pipeline.py --db-dir app/data --reuse --threshold 0.65 --margin-min 0.07
```

CI 另外做两件事：`compileall` 语法检查，以及校验 README 里的现行口径（7552 维 / 224 条 / 阈值 0.65 / 领先幅度 0.07 / 准确率 93.3）——防止代码改了而文档漂移。
