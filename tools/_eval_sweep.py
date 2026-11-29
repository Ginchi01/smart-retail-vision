# -*- coding: utf-8 -*-
"""阈值/领先幅度扫描：在生产特征库上跑多组配置，统一打印结果（结果落 logs/eval_*.log）。"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
BASE = [os.path.join(ROOT, "tools", "eval_pipeline.py"),
        "--detector", "yolo", "--reuse", "--db-dir", os.path.join(ROOT, "app", "data"),
        "--test-dir", os.path.join(ROOT, "dataset", "yolo", "images", "test"),
        "--meta", os.path.join(ROOT, "dataset", "yolo", "meta.json")]

RUNS = [(0.65, 0.07), (0.55, 0.07), (0.45, 0.07), (0.65, 0.0), (0.55, 0.0), (0.45, 0.0)]

KEYS = ["识别正确", "串货", "拒绝识别", "漏检", "单品准确率"]

print("threshold margin | " + " | ".join(KEYS))
for thr, mar in RUNS:
    cmd = BASE + ["--threshold", str(thr), "--margin-min", str(mar)]
    out = subprocess.run([PY] + cmd, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout
    log = os.path.join(ROOT, "logs", "eval_t%.2f_m%.2f.log" % (thr, mar))
    open(log, "w", encoding="utf-8").write(out)
    vals = []
    for k in KEYS:
        m = re.search(k + r".*?:\s*([0-9.]+)", out)
        vals.append(m.group(1) if m else "?")
    print("%9.2f %6.2f | %s" % (thr, mar, " | ".join(vals)))
