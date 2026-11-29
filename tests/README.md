# -*- coding: utf-8 -*-
"""纯函数测试只覆盖比对着色/缩放/判据这一层。

注意：模型权重与数据集不入库（体积原因），所以 CI 跑不了端到端评测。
完整评测需本地执行：
    python tools\eval_pipeline.py --db-dir app/data --reuse --threshold 0.65 --margin-min 0.07
"""
