# -*- coding: utf-8 -*-
"""
倾斜对齐 + 等比例缩放（PPT 4.4.2 / 4.4.3）

1) minAreaRect 求最小外接矩形 -> 旋正（把长边摆成竖直方向，消除拍摄/摆放倾角）
2) 按矩形尺寸裁剪，等比缩放 + 白边填充到 224x224
   注意：一定保持长宽比例，包装形状本身是重要特征（拉伸会破坏特征）
"""
import cv2
import numpy as np


def upright_crop(bgr, box, out_size=384, pad_ratio=0.04, margin=0.04):
    """把 4 点框内的商品旋转成正立，并等比例缩放到 out_size。

    margin 从 8% 收到 4%：实拍时这圈外扩正好是桌面/货架背景，
    会把颜色特征污染成"深色背景 + 商品"，和注册的白底图对不上。
    """
    rect = cv2.minAreaRect(box.astype(np.float32))
    (cx, cy), (rw, rh), ang = rect
    if rw <= 0 or rh <= 0:
        return None

    # 统一成长边竖直：若宽大于高，交换尺寸并把角度转 90°
    if rw > rh:
        rw, rh = rh, rw
        ang += 90

    # 旋转原图，使该矩形轴对齐
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    h, w = bgr.shape[:2]
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - cx
    M[1, 2] += nh / 2 - cy
    rot = cv2.warpAffine(bgr, M, (nw, nh), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)

    # 以矩形中心裁出 (rw, rh)
    pw, ph = rw * (1 + 2 * margin), rh * (1 + 2 * margin)
    patch = cv2.getRectSubPix(rot, (max(4, int(pw)), max(4, int(ph)),), (nw / 2, nh / 2))
    if patch is None or patch.size == 0:
        return None
    return letterbox(patch, out_size, pad_ratio)


def letterbox(img, out_size=224, pad_ratio=0.04):
    """等比缩放到 out_size 内，剩余区域用白边填充（保持商品形状特征）。"""
    h, w = img.shape[:2]
    target = int(out_size * (1 - 2 * pad_ratio))
    s = min(target / w, target / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    rs = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((out_size, out_size, 3), 255, np.uint8)
    ox, oy = (out_size - nw) // 2, (out_size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rs
    return canvas


def crop_by_bbox(bgr, bbox, pad=0.06):
    """仅用轴对齐框粗裁（用于不关心倾角的快速预览）。"""
    x0, y0, x1, y1 = bbox
    h, w = bgr.shape[:2]
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    return bgr[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
