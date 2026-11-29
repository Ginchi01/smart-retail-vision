# -*- coding: utf-8 -*-
"""把实拍图（含增强变体）按 3:1 拆进 yolo_v2 的 real_train / real_val，并写最终 data yaml。"""
import os
import random
import shutil

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
SRC_I = os.path.join(ROOT, "dataset", "yolo", "images", "real")
SRC_L = os.path.join(ROOT, "dataset", "yolo", "labels", "real")
DST = os.path.join(ROOT, "dataset", "yolo_v2")

files = [f for f in sorted(os.listdir(SRC_I)) if f.lower().endswith(".jpg")]
random.Random(7).shuffle(files)
for split, names in (("real_train", files[:28]), ("real_val", files[28:])):
    for d in (os.path.join(DST, "images", split), os.path.join(DST, "labels", split)):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
    for f in names:
        shutil.copy(os.path.join(SRC_I, f), os.path.join(DST, "images", split, f))
        lab = f[:-4] + ".txt"
        src = os.path.join(SRC_L, lab)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(DST, "labels", split, lab))
        else:
            open(os.path.join(DST, "labels", split, lab), "w").close()

yaml = """path: {p}
train:
  - images/train
  - images/real_train
val:
  - images/val
  - images/real_val
names:
  0: product
""".format(p=DST.replace("\\", "/"))
open(os.path.join(DST, "data_v2.yaml"), "w", encoding="utf-8").write(yaml)
print("real_train %d / real_val %d" % (len(files[:28]), len(files[28:])))
print(open(os.path.join(DST, "data_v2.yaml"), encoding="utf-8").read())
