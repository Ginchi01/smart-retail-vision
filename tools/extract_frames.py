# -*- coding: utf-8 -*-
"""
视频抽帧（对应 PPT 3.2.2：训练集/测试集/注册集三段视频）

- 按固定步长采样，帧间差异过小的自动丢弃（避免"数据过于重复"）
- 输出 dataset/frames/<视频名>/xxxx.jpg

用法：
    python tools/extract_frames.py dataset/videos/registration.mp4 --step 5
    python tools/extract_frames.py dataset/videos --step 5 --out dataset/frames
"""
import argparse
import os
import sys

import cv2
import numpy as np


def frame_sig(bgr):
    """把一帧压成小灰度图，作为去重用的指纹。"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)


def split_videos(path):
    if os.path.isdir(path):
        exts = (".mp4", ".avi", ".mov", ".mkv", ".MP4", ".MOV")
        return [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.endswith(exts)]
    return [path]


def extract(video, out_root, step=5, diff_thr=4.0, max_frames=2000):
    name = os.path.splitext(os.path.basename(video))[0]
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print("[skip] 打不开 " + video)
        return 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    idx = kept = 0
    last = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            sig = frame_sig(frame)
            if last is None or float(np.abs(sig - last).mean()) >= diff_thr:
                cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
                    os.path.join(out, "%04d.jpg" % kept))
                kept += 1
                last = sig
        idx += 1
        if kept >= max_frames:
            break
    cap.release()
    print("[frames] %s  总帧 %d / fps %.1f -> 保留 %d 张 -> %s" % (name, total, fps, kept, out))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="视频文件或视频目录")
    ap.add_argument("--step", type=int, default=5, help="每 N 帧取 1 帧")
    ap.add_argument("--diff", type=float, default=4.0, help="帧间差异阈值，越小保留越多")
    ap.add_argument("--out", default=None, help="输出根目录，默认 dataset/frames")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_root = args.out or os.path.join(root, "dataset", "frames")
    os.makedirs(out_root, exist_ok=True)
    tot = 0
    for v in split_videos(args.path):
        tot += extract(v, out_root, args.step, args.diff)
    print("共提取 %d 张" % tot)


if __name__ == "__main__":
    main()
