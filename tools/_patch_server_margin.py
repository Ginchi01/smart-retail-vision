# -*- coding: utf-8 -*-
"""给 server.py 接入 margin_min 配置（一次性补丁脚本）。"""
import io

P = r"C:\Users\芦靖琪\Desktop\智慧商超\app\server.py"
s = io.open(P, encoding="utf-8").read()

pairs = [
    ('    "threshold": 0.55,\n}', '    "threshold": 0.55,\n    "margin_min": 0.06,\n}'),
    ('        _pipe.threshold = CFG["threshold"]',
     '        _pipe.threshold = CFG["threshold"]\n        _pipe.margin_min = CFG["margin_min"]'),
    ('    ap.add_argument("--threshold", type=float, default=0.55)',
     '    ap.add_argument("--threshold", type=float, default=0.55)\n'
     '    ap.add_argument("--margin-min", type=float, default=0.06,\n'
     '                    help="top1 必须领先 top2 的分数，低于该值时判 unknown")'),
    ('               yolo_conf=args.yolo_conf, threshold=args.threshold)',
     '               yolo_conf=args.yolo_conf, threshold=args.threshold,\n'
     '               margin_min=args.margin_min)'),
    ('    _pipe.threshold = args.threshold',
     '    _pipe.threshold = args.threshold\n    _pipe.margin_min = args.margin_min'),
]
for old, new in pairs:
    if old not in s:
        print("miss:", old[:40])
    s = s.replace(old, new, 1)
io.open(P, "w", encoding="utf-8").write(s)
print("patched")
