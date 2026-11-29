# -*- coding: utf-8 -*-
"""image io：兼容中文/Unicode 路径的读写与 base64。"""
import base64
import os

import cv2
import numpy as np


def imread_u(path, flag=cv2.IMREAD_COLOR):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flag)


def imwrite_u(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError("encode failed: " + path)
    buf.tofile(path)


def imdecode_bytes(data, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.frombuffer(data, np.uint8), flag)


def b64_to_img(b64, flag=cv2.IMREAD_COLOR):
    """支持 data:image/jpeg;base64,xxx 与裸 base64。"""
    if "," in b64[:64]:
        b64 = b64.split(",", 1)[1]
    return imdecode_bytes(base64.b64decode(b64), flag)


def img_to_b64(img, ext=".jpg", quality=90):
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
