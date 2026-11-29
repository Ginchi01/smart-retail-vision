# -*- coding: utf-8 -*-
"""同步 D:\\求职\\简历填写总稿.md 里商超项目与技术栈的旧表述。"""
import io, os, shutil, sys, time

P = r"D:\求职\简历填写总稿.md"
REPL = [
    ("以 YOLOv11-seg 完成商品实例分割，结合 ResNet50 提取 2048 维特征与余弦相似度检索实现商品识别，叠加 IOU+质心多目标跟踪与 7 帧 5 票稳定决策；实现检测后处理过滤与困难样本挖掘，配套 PyQt5 收银台界面。",
     "自训 YOLOv8n 完成单类商品检测（1600 张合成场景 + 36 张实拍微调，mAP50 0.995），识别用 DenseNet121 主干提 1024 全局 + 2×3 网格局部 + 384 维颜色 = 7552 维特征做余弦检索 + top-5 投票，并加“top1 领先 top2 ≥ 0.07”的领先幅度判据，分不清即判未注册；463 件测试集串货 0、识别 93.3%；配套 Flask 收银台与安卓端离线版。"),
    ("以 YOLOv11-seg 完成多商品实例分割，后处理按面积比、掩码填充率与 IOU 去重过滤；ResNet50（TorchScript）提取 2048 维归一化特征，基于 SQLite + NumPy 实现余弦相似度 Top-K 检索识别。",
     "以自训 YOLOv8n 完成多商品单类检测，后处理按重叠框 IoU≥0.25 / 包含度≥0.8 去重，避免一件商品被切成两件；DenseNet121 主干提取 7552 维 L2 归一特征，基于 SQLite + NumPy 实现余弦相似度 Top-5 投票与领先幅度判据。"),
    ("计算机视觉：PyTorch、Ultralytics YOLOv11（检测/实例分割/分类）、ResNet50、OpenCV、迁移学习、序数分类评估",
     "计算机视觉：PyTorch、Ultralytics YOLO（检测/分类）、DenseNet121/ResNet50 主干特征、OpenCV、ONNX Runtime、迁移学习、开放集识别（阈值+领先幅度+top-k 投票）、序数分类评估"),
    ("Python、Java、C++、SQL、PyTorch、YOLOv11、OpenCV、ResNet50、PyQt5、",
     "Python、Java、C++、SQL、PyTorch、YOLO 系列、OpenCV、DenseNet121/ResNet50、Flask、PyQt5、"),
    ("熟悉 YOLOv11 检测/分割/分类、ResNet50 特征检索与 RUS-CHN 骨龄计分；",
     "熟悉 YOLO 检测/分类、主干特征（7552 维）检索与 RUS-CHN 骨龄计分；"),
]

s = io.open(P, encoding="utf-8").read()
miss = []
for old, new in REPL:
    if old in s:
        s = s.replace(old, new)
    else:
        miss.append(old[:30])
if miss:
    print("未命中：", miss)
bak = P.replace(".md", "_改前备份_%s.md" % time.strftime("%Y%m%d%H%M"))
shutil.copy2(P, bak)
io.open(P, "w", encoding="utf-8").write(s)
print("已写入，备份=%s" % os.path.basename(bak))
