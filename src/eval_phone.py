# -*- coding: utf-8 -*-
"""跨设备测试：在「手机拍摄批」上评估（训练时完全没见过这批）。

    python src/eval_phone.py --ckpt out/v5_nophone/model.pt

train4 里有 3,311 张 1800x4000 的手机竖拍（Xiaomi EXIF），标签富集严重
（苔厚 97.5%、裂纹 83.5%）。它们被排除在训练集外，作为**真实手机照片**
的替身：同一套标注、不同拍摄设备。

能测的只有 train4 标过的那四项（齿痕/裂纹/瘀点/瘀斑），四轴它没有标注。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from data import TongueDataset, from_train4
from roi import tongue_roi
from model import TongueNet
from schema import ATOM_NAME, BINARIES
from train import Cfg

T4 = Path(r"D:/workspace/src/tcm/model/tongue")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", type=int, default=0,
                    help="0=从 checkpoint 里读训练尺寸")
    ap.add_argument("--batch", choices=["phone", "other"], default="phone",
                    help="phone=手机竖拍批（训练未见），other=同源非手机批")
    ap.add_argument("--roi", choices=["none", "center", "color", "texture"],
                    default="none", help="推理前是否先裁舌体 ROI")
    args = ap.parse_args()

    cfg = Cfg()
    use_phone = args.batch == "phone"
    phone = from_train4(T4, phone=use_phone)
    tag = "手机拍摄批（训练未见）" if use_phone else "同源非手机批"
    print(f"{tag} {len(phone)} 张")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    size = args.size or int((ck.get("cfg") or {}).get("size", 224))
    print(f"推理尺寸 {size}")
    model = TongueNet().to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # ROI 必须在原始分辨率上做：交给 Dataset 的预载阶段，
    # 不能在缩到 256 的数组上再裁一次（那等于二次压缩，且与训练不一致）
    ds = TongueDataset(phone, False, size, preload=True, roi=args.roi)
    if args.roi != "none":
        print(f"已应用 ROI={args.roi}（原始分辨率）")
    dl = DataLoader(ds, batch_size=64, shuffle=False)
    preds = {a: [] for a in BINARIES}
    gts = {a: [] for a in BINARIES}
    with torch.no_grad():
        for x, tg in dl:
            out = model(x.to(device))
            for a in BINARIES:
                preds[a] += (torch.sigmoid(out[f"bin:{a}"]) >= 0.5).long().cpu().tolist()
                gts[a] += [int(v) for v in tg[a].tolist() if v >= 0]

    print(f"\n{'原子':8s} {'正类':>6s} {'P':>6s} {'R':>6s} {'F1':>6s}")
    for a in BINARIES:
        y, p = np.array(gts[a]), np.array(preds[a])
        if len(set(y)) < 2:
            print(f"{ATOM_NAME[a]:8s} {int(y.sum()):6d}   单一类别，指标无意义")
            continue
        print(f"{ATOM_NAME[a]:8s} {int(y.sum()):6d} "
              f"{precision_score(y, p, zero_division=0):6.3f} "
              f"{recall_score(y, p, zero_division=0):6.3f} "
              f"{f1_score(y, p, zero_division=0):6.3f}")


if __name__ == "__main__":
    main()
