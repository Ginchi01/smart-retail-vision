# -*- coding: utf-8 -*-
"""打印简历 docx 的段落与 run，便于定位待改文本。"""
import sys
from docx import Document

p = sys.argv[1]
d = Document(p)
for i, para in enumerate(d.paragraphs):
    t = para.text.strip()
    if not t:
        continue
    print("[%02d] %s" % (i, t))
    for j, r in enumerate(para.runs):
        print("    run%d(b=%s sz=%s): %r" % (j, r.bold, r.font.size, r.text))
print("--- tables:", len(d.tables))
for ti, tb in enumerate(d.tables):
    for ri, row in enumerate(tb.rows):
        print("T%d R%d: %s" % (ti, ri, " | ".join(c.text.strip().replace("\n", " / ") for c in row.cells)))
