# -*- coding: utf-8 -*-
"""把默认阈值/领先幅度改成 0.65 / 0.07（一次性补丁）。"""
import io

JOBS = [
    ("app/server.py", [('"threshold": 0.55,', '"threshold": 0.65,'),
                       ('"margin_min": 0.06,', '"margin_min": 0.07,'),
                       ('default=0.55)', 'default=0.65)'),
                       ('default=0.06,', 'default=0.07,')]),
    ("app/core/pipeline.py", [("threshold=0.72,", "threshold=0.65,"),
                              ("margin_min=0.06", "margin_min=0.07")]),
    ("app/core/db.py", [("threshold=0.72, min_votes=2, margin_min=0.06",
                         "threshold=0.65, min_votes=2, margin_min=0.07")]),
]

for path, subs in JOBS:
    s = io.open(path, encoding="utf-8").read()
    for a, b in subs:
        if a in s:
            s = s.replace(a, b)
            print("ok", path, a, "->", b)
        else:
            print("miss", path, a)
    io.open(path, "w", encoding="utf-8").write(s)
