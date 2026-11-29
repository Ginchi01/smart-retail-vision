# -*- coding: utf-8 -*-
"""
按包装类别训练 4 个分类模型（PPT 4.1 / 4.3）

为什么是 4 个：袋装/盒装/瓶装/罐装的成像特征差异大（褶皱、反光、圆柱透视、金属高光），
拆成 4 个专用模型，每个只拟合一类包装的内部差异，精度更高、也更方便单独迭代。
识别阶段仍然用主干网络特征 + 向量库（支持动态上新），分类模型是"精度增强项"。

用法：
    python tools/train_classifier.py --pack 袋装 --epochs 12
    python tools/train_classifier.py --pack all  --arch resnet50 --epochs 8
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLS = os.path.join(ROOT, "dataset", "cls")
OUT = os.path.join(ROOT, "app", "models")


def build_model(arch, n_cls):
    if arch == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        m.classifier = nn.Linear(m.classifier.in_features, n_cls)
        return m
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_cls)
        return m
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, n_cls)
        return m
    raise ValueError("unsupported arch " + arch)


def transforms_for(img):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.25, 0.25, 0.15, 0.05),
        transforms.RandomRotation(8),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(img * 1.14)), transforms.CenterCrop(img),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return train_tf, val_tf


def train_one(pack, arch, epochs, bs, lr, img, device):
    tr_dir = os.path.join(CLS, "train", pack)
    va_dir = os.path.join(CLS, "val", pack)
    if not os.path.isdir(tr_dir):
        print("[skip] %s 没有训练数据" % pack)
        return None
    tf_tr, tf_va = transforms_for(img)
    tr = datasets.ImageFolder(tr_dir, tf_tr)
    classes = tr.classes
    if len(classes) < 2:
        print("[skip] %s 类别数不足（%d），至少 2 类才能训练分类器" % (pack, len(classes)))
        return None
    tr_loader = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=0)

    va_loader, va_names = None, []
    if os.path.isdir(va_dir):
        va_all = datasets.ImageFolder(va_dir)
        va_items = []
        for path, y in va_all.samples:
            cname = va_all.classes[y]
            if cname in classes:          # 只在训练集里出现过的类才能评估
                va_items.append((path, classes.index(cname)))
        if va_items:
            from PIL import Image
            from torch.utils.data import Dataset

            class ListDS(Dataset):
                def __init__(self, items, tf):
                    self.items, self.tf = items, tf

                def __len__(self):
                    return len(self.items)

                def __getitem__(self, i):
                    p, y = self.items[i]
                    return self.tf(Image.open(p).convert("RGB")), y

            va_loader = DataLoader(ListDS(va_items, tf_va), batch_size=bs,
                                   shuffle=False, num_workers=0)
            va_names = [classes[y] for _, y in va_items]

    model = build_model(arch, len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    lossf = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        model.train()
        tot = correct = 0
        run = 0.0
        t0 = time.time()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = lossf(out, y)
            loss.backward()
            opt.step()
            run += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            tot += x.size(0)
        sched.step()
        msg = "[%s/%s] epoch %d/%d  loss %.3f  train_acc %.1f%%  %.1fs" % (
            pack, arch, ep, epochs, run / max(1, tot), 100 * correct / max(1, tot), time.time() - t0)
        if va_loader is not None:
            model.eval()
            vc = vt = 0
            with torch.no_grad():
                for x, y in va_loader:
                    x, y = x.to(device), y.to(device)
                    pred = model(x).argmax(1)
                    vc += (pred == y).sum().item()
                    vt += y.size(0)
            msg += "  val_acc %.1f%%" % (100 * vc / max(1, vt))
        print(msg)

    os.makedirs(OUT, exist_ok=True)
    ckpt = os.path.join(OUT, "cls_%s_%s.pth" % (pack, arch))
    torch.save({"arch": arch, "classes": classes, "state": model.state_dict(),
                "pack": pack, "img": img}, ckpt)
    print("[save] %s" % ckpt)
    return {"pack": pack, "classes": classes, "ckpt": ckpt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="all", help="袋装/盒装/瓶装/罐装/all")
    ap.add_argument("--arch", default="densenet121")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img", type=int, default=224)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    packs = ["袋装", "盒装", "瓶装", "罐装"] if args.pack == "all" else [args.pack]
    summary = []
    for p in packs:
        r = train_one(p, args.arch, args.epochs, args.bs, args.lr, args.img, device)
        if r:
            summary.append(r)
    print("\n训练完成：%s" % json.dumps([s["pack"] for s in summary], ensure_ascii=False))
    print("权重目录：%s" % OUT)


if __name__ == "__main__":
    main()
