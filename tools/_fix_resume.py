# -*- coding: utf-8 -*-
"""改写简历中「智慧商超」条目与技能栏，使其与代码实现一致（改前自动备份）。"""
import io, os, shutil, sys, time
from docx import Document

PATHS = [
    r"D:\求职\芦靖琪-简历-AI工程师实习-终版.docx",
    r"D:\求职\芦靖琪-简历-AI工程师实习-带照片版.docx",
]

TAG_OLD = "YOLOv11-seg · ResNet50"
TAG_NEW = "YOLOv8n · DenseNet121"

B1_OLD = ("货架商品叠放遮挡严重，实例分割比检测更适合切出单个目标。YOLOv11-seg 出掩码后，按面积比、掩码填充率和 IoU 过滤重复与误检；"
          "识别用 ResNet50（TorchScript）提2048维特征做余弦检索——新增商品只要入库一张图，不用重训分类头。")
B1_NEW = ("货架商品叠放遮挡，先解决“切出单个目标”：自训 YOLOv8n 单类检测器（1600 张合成场景 + 36 张实拍微调，mAP50 0.995），"
          "把一件商品被切成多个框的漏检从 124 件压到 2 件。识别不走分类头：DenseNet121 主干提 1024 全局 + 2×3 网格局部 + 384 维颜色 = 7552 维特征做余弦检索，"
          "新增商品只需入库一张图、零重训。")

B2_OLD = ("单帧误检会让结算数量跳变，所以加了 IoU+质心跟踪，7帧窗口里5票才计入。"
          "配套商品建库、阈值校准与 PyQt5 收银台，满足自助结算的实时性要求。")
B2_NEW = ("这是开放集场景，认错比不认更贵：除余弦阈值 0.65 外，加 top-5 投票与“top1 领先 top2 ≥ 0.07”的领先幅度判据，分不清就判未注册、不进购物车。"
          "463 件测试集上串货 0、识别 93.3%；关掉幅度判据可到 98.7% 但出现 2 件串货，取舍与逐件拒识归因都写进了验收记录。"
          "配套 28 SKU 商品库、阈值/幅度扫描脚本、Flask 收银台与安卓端离线版（7552 维特征与电脑端余弦相似度 1.0000）。")

SKILL_OLD = "PyTorch、Ultralytics YOLOv11（检测 / 实例分割 / 分类）、ResNet50、OpenCV、迁移学习、序数分类评估。"
SKILL_NEW = ("PyTorch、Ultralytics YOLO（检测 / 分类）、DenseNet121 / ResNet50 主干特征、OpenCV、ONNX Runtime、迁移学习、"
             "开放集识别（阈值 + 领先幅度 + top-k 投票）、序数分类评估。")


def patch(path):
    d = Document(path)
    hits = {"tag": 0, "b1": 0, "b2": 0, "skill": 0}
    for para in d.paragraphs:
        for r in para.runs:
            t = r.text
            if TAG_OLD in t:
                r.text = t.replace(TAG_OLD, TAG_NEW); hits["tag"] += 1
            elif B1_OLD in t:
                r.text = t.replace(B1_OLD, B1_NEW); hits["b1"] += 1
            elif B2_OLD in t:
                r.text = t.replace(B2_OLD, B2_NEW); hits["b2"] += 1
            elif SKILL_OLD in t:
                r.text = t.replace(SKILL_OLD, SKILL_NEW); hits["skill"] += 1
    if not all(hits.values()):
        print("!! %s 未全部命中：%s —— 跳过写入" % (os.path.basename(path), hits))
        return False
    bak = path.replace(".docx", "_改前备份_%s.docx" % time.strftime("%Y%m%d%H%M"))
    shutil.copy2(path, bak)
    d.save(path)
    print("OK %s  %s  备份=%s" % (os.path.basename(path), hits, os.path.basename(bak)))
    return True


ok = all([patch(p) for p in PATHS if os.path.exists(p)])
print("全部完成" if ok else "存在未完成文件")
