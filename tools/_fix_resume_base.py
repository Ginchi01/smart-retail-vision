# -*- coding: utf-8 -*-
"""改「芦靖琪-简历-AI工程师实习.docx」（基础版）里的商超条目与技能栏。"""
import os, shutil, time
from docx import Document

P = r"D:\求职\芦靖琪-简历-AI工程师实习.docx"

REPL = [
    ("YOLOv11-seg · ResNet50", "YOLOv8n · DenseNet121"),
    ("以 YOLOv11-seg 完成多商品实例分割，后处理按面积比、掩码填充率与 IOU 去重过滤；ResNet50（TorchScript）提取 2048 维归一化特征，基于余弦相似度实现商品 Top-K 检索识别。",
     "自建 1600 张合成训练图（商品剪影贴合成背景，粘贴位置即标注，免人工标框），训练 YOLOv8n 单类检测器，val mAP50 达 0.995；后处理按重叠框 IoU≥0.25 / 包含度≥0.8 去重，把一件商品被切成两件的重复计价修掉。"),
    ("设计 IOU + 质心联合跟踪与「7 帧窗口 5 票」稳定决策，抑制单帧误检；实现商品批量建库、阈值校准与困难负样本挖掘，配套 PyQt5 收银台界面。",
     "识别走主干特征而非分类头：DenseNet121 提 1024 维全局语义 + 2×3 网格局部 + 384 维 HSV 颜色，共 7552 维做余弦检索 + top-5 投票，并加「top1 领先 top2 ≥ 0.07」判据，分不清即判未注册；463 件实测 93.3%、串货 0。工程侧另有 20 个 pytest 与 CI 口径校验（维度/阈值/准确率），防止文档漂移。"),
    ("PyTorch、Ultralytics YOLOv11（检测 / 实例分割 / 分类）、ResNet50、OpenCV、迁移学习、序数分类评估。",
     "PyTorch、Ultralytics YOLO（检测 / 分类）、DenseNet121 / ResNet50 主干特征、OpenCV、ONNX Runtime、迁移学习、开放集识别（阈值 + 领先幅度 + top-k 投票）、序数分类评估。"),
]

d = Document(P)
miss = []
for old, new in REPL:
    hit = False
    for para in d.paragraphs:
        for r in para.runs:
            if old in r.text:
                r.text = r.text.replace(old, new)
                hit = True
                break
        if hit:
            break
    if not hit:
        miss.append(old[:28])
if miss:
    print("未命中：", miss)
else:
    bak = P.replace(".docx", "_改前备份_%s.docx" % time.strftime("%Y%m%d%H%M"))
    shutil.copy2(P, bak)
    d.save(P)
    print("已写入 %s，备份 %s" % (os.path.basename(P), os.path.basename(bak)))
