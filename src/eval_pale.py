# -*- coding: utf-8 -*-
"""评估"淡白辅助头"：四分类 vs 二分类，以及两者的融合规则。

背景：四分类里"舌淡"与"舌淡红"在色彩上重叠严重（百度集 a* 差 3.7，组内 SD 5–7）。
二分类能利用 TongueDx 的 3,281 张 Pale=0 负例，四分类会把这些图当"未标"丢掉。

    python src/eval_pale.py --base v17_tdx --pale v31_axes_pale
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from data import TongueDataset, build_samples, from_tonguedx, tonguedx_test_ids
from model import TongueNet
from schema import AXES
from train import Cfg, split

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(r"D:/workspace/src/tongue-train/out/v31_axes_pale")


def load(tag: str):
    p = Path(r"D:/workspace/src/tongue-train/out") / tag / "model.pt"
    ck = torch.load(p, map_location=DEV)
    cfg = ck.get("cfg") or {}
    net = TongueNet(backbone=cfg.get("backbone", "resnet50"),
                    with_pale=bool(cfg.get("pale_head", False))).to(DEV)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, int(cfg.get("size", 224))


def run(net, rows, size):
    dl = DataLoader(TongueDataset(rows, False, size, preload=True),
                    batch_size=64, shuffle=False)
    col, pale = [], []
    with torch.no_grad():
        for x, _ in dl:
            o = net(x.to(DEV))
            col.extend(torch.softmax(o["axis:color"], 1).cpu().numpy().tolist())
            if "aux:pale" in o:
                pale.extend(torch.sigmoid(o["aux:pale"]).cpu().tolist())
    return np.array(col), (np.array(pale) if pale else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v17_tdx")
    ap.add_argument("--pale", default="v31_axes_pale")
    args = ap.parse_args()

    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    _, _, te = split(build_samples(cfg), cfg)
    # 用 pale 标签筛样本：TongueDx 只有 Pale=1 的图才标 color，
    # 但 Pale=0 的 800 多张正是辅助头最需要的负例（四分类把它们当"未标"丢了）。
    sets = {
        "百度": [s for s in te if s.source == "baidu" and s.pale is not None],
        "TMC": [s for s in te if s.source == "tmc" and s.pale is not None],
        "TongueDx": [s for s in from_tonguedx(only_ids=tonguedx_test_ids())
                     if s.pale is not None],
    }

    nb, sb = load(args.base)
    np_, sp = load(args.pale)

    print(f"{'来源':10s}{'n(淡白/总)':>12s}{'四分类 淡白召回':>16s}{'辅助头 召回(10%FPR)':>20s}{'辅助头 AUROC':>13s}")
    for name, rows in sets.items():
        if not rows:
            continue
        is_pale = np.array([s.pale == 1 for s in rows])
        if is_pale.sum() == 0:
            continue
        col_b, _ = run(nb, rows, sb)
        rec_b = float((col_b.argmax(1)[is_pale] == 1).mean())

        col_n, pale_p = run(np_, rows, sp)
        rec_n = float((col_n.argmax(1)[is_pale] == 1).mean())
        line = f"{name:10s}{str(int(is_pale.sum())) + '/' + str(len(rows)):>12s}{rec_b:>16.2f}"
        if pale_p is not None:
            au = roc_auc_score(is_pale.astype(int), pale_p)
            thr = float(np.quantile(pale_p[~is_pale], 0.90))
            rec_p = float((pale_p[is_pale] >= thr).mean())
            line += f"{rec_p:>20.2f}{au:>13.3f}"
        print(line)

    # 融合：辅助头判"淡白"且四分类前二含淡/淡红时，改为舌淡
    print("\n融合规则（辅助头 ≥10%FPR 阈值 且 四分类 top2 含 舌淡/舌淡红 → 判舌淡）：")
    for name, rows in sets.items():
        if not rows:
            continue
        is_pale = np.array([s.pale == 1 for s in rows])
        if is_pale.sum() == 0:
            continue
        col, pale_p = run(np_, rows, sp)
        if pale_p is None:
            continue
        thr = float(np.quantile(pale_p[~is_pale], 0.90))
        top2 = np.argsort(-col, axis=1)[:, :2]
        gate = (pale_p >= thr) & np.isin(top2, [0, 1]).any(axis=1)
        pred = col.argmax(1).copy()
        pred[gate] = 1
        print(f"  {name:10s} 淡白召回 {float((pred[is_pale]==1).mean()):.2f}"
              f" | 非淡白误判 {float((pred[~is_pale]==1).mean()):.2f}")


if __name__ == "__main__":
    main()
