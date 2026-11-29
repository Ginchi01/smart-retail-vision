# -*- coding: utf-8 -*-
"""
特征提取（PPT 第 4 节）

- 主干网络：DenseNet121（可选 ResNet101），ImageNet 预训练
- 取"主干输出"而不是分类头输出：保留细粒度外观语义，支持动态注册新商品
- 池化 -> 1024 维语义向量；再拼接 颜色直方图 256 维（区分同形不同品牌的包装）
- 两级 L2 归一化，保证余弦相似度等价于点积
"""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import models

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class FeatureExtractor:
    def __init__(self, arch="densenet121", device=None, torch_home=None):
        if torch_home:
            os.environ["TORCH_HOME"] = torch_home
        self.arch = arch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net, self.dim = self._build(arch)
        self.net.eval().to(self.device)
        self.color_weight = 0.45
        self.patch_weight = 0.5      # 2×3 网格局部特征的权重（相对全局特征）
        self.input_size = 384        # 224 下品牌字/条码基本被压成色块，提到 384 才留得住细节
        self.tta = True

    @staticmethod
    def _build(arch):
        if arch == "densenet121":
            w = models.DenseNet121_Weights.IMAGENET1K_V1
            m = models.densenet121(weights=w)
            net = m.features                     # 输出 1024 通道
            dim = 1024
        elif arch == "densenet169":
            w = models.DenseNet169_Weights.IMAGENET1K_V1
            m = models.densenet169(weights=w)
            net = m.features
            dim = 1664
        elif arch == "resnet101":
            w = models.ResNet101_Weights.IMAGENET1K_V2
            m = models.resnet101(weights=w)
            net = nn.Sequential(*list(m.children())[:-2])   # 到 layer4，2048 通道
            dim = 2048
        elif arch == "resnet50":
            w = models.ResNet50_Weights.IMAGENET1K_V2
            m = models.resnet50(weights=w)
            net = nn.Sequential(*list(m.children())[:-2])
            dim = 2048
        else:
            raise ValueError("unknown arch " + arch)
        return net, dim

    def _to_tensor(self, bgr_list):
        batch = []
        for bgr in bgr_list:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            # 注意：不在这里做 resize，align 阶段已按 224 等比缩放
            rgb = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
            batch.append(rgb.transpose(2, 0, 1))
        t = torch.from_numpy(np.stack(batch)).float()
        t = t.to(self.device)
        t = (t - torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)) / \
            torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)
        return t

    @staticmethod
    def _color_hist(bgr, bins=(6, 8, 8)):
        """在裁剪图的中部区域统计 HSV 直方图。

        商品主体（尤其浅色瓶身）会占满整幅图，整图直方图几乎全是白色，
        品牌色区分不出来。取中间 70% 区域（大致对应瓶身标签/包装正面）更能反映品牌。
        """
        h, w = bgr.shape[:2]
        y0, y1 = int(h * 0.15), int(h * 0.85)
        x0, x1 = int(w * 0.15), int(w * 0.85)
        roi = bgr[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist.astype(np.float32)

    def extract(self, bgr_list, tta=None):
        """返回 (N, dim+color) 的 L2 归一化特征矩阵。

        tta=True 时同时前向"原图 + 水平翻转"，两路特征取平均，
        对拍摄角度/左右镜像更稳（商品摆放方向不确定时尤其有用）。
        """
        if not bgr_list:
            return np.zeros((0, 1), np.float32)
        if tta is None:
            tta = self.tta
        n = len(bgr_list)
        aug = list(bgr_list) + ([cv2.flip(b, 1) for b in bgr_list] if tta else [])

        x = self._to_tensor(aug)
        with torch.no_grad():
            fmap = self.net(x)                                  # (N,C,H,W)  7x7
            g = torch.nn.functional.adaptive_avg_pool2d(fmap, 1).flatten(1)
            g = torch.nn.functional.normalize(g, dim=1)         # 全局语义
            # 2×3 网格局部特征：品牌字/Logo/规格条码往往只占包装的一小块，
            # 只做全局池化会被白底平均掉，同一类白纸盒之间几乎不可分。
            c = fmap.shape[1]
            st = torch.nn.functional.adaptive_avg_pool2d(fmap, (2, 3))   # (N,C,2,3)
            st = st.flatten(2).permute(0, 2, 1).reshape(-1, c)           # (N*6,C)
            st = torch.nn.functional.normalize(st, dim=1).view(fmap.shape[0], -1)
            sem = torch.cat([g, self.patch_weight * st], dim=1)
            sem = torch.nn.functional.normalize(sem, dim=1)
        sem = sem.cpu().numpy().astype(np.float32)
        if tta:
            sem = sem.reshape(2, n, -1).mean(axis=0)
            sem = sem / (np.linalg.norm(sem, axis=1, keepdims=True) + 1e-8)

        col = np.stack([self._color_hist(b) for b in bgr_list])
        col = col / (np.linalg.norm(col, axis=1, keepdims=True) + 1e-8)
        out = np.concatenate([sem, self.color_weight * col], axis=1)
        out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
        return out.astype(np.float32)

    def extract_one(self, bgr):
        return self.extract([bgr])[0]


_singleton = {}


def get_extractor(arch="densenet121", device=None, torch_home=None):
    key = (arch, device)
    if key not in _singleton:
        _singleton[key] = FeatureExtractor(arch=arch, device=device, torch_home=torch_home)
    return _singleton[key]

