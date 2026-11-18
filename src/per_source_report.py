# -*- coding: utf-8 -*-
"""分来源指标报告：把"整体准确率"拆成每个来源各自的数字。

为什么必须分来源：同一个模型舌淡在 TongueDx 上召回 .96、在百度上 .50，
混在一起算成 .81，既看不出问题也看不出优势。合并来源的均值会被样本多的
来源主导，掩盖域间的真实差异。

    python src/per_source_report.py            # 默认 v17 四轴 + v24 舌形
    python src/per_source_report.py --axes-ckpt ../out/v31_pale/model.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (TongueDataset, build_samples, from_tonguedx, from_train4,
                  tonguedx_test_ids)
from honest_eval import cross_fit
from model import TongueNet
from schema import ATOM_NAME, AXES
from sklearn.metrics import roc_auc_score
from train import Cfg, split

DEV = "cuda" if torch.cuda.is_available() else "cpu"
T4 = Path(r"D:/workspace/src/tcm/model/tongue")
SPLIT = Path(r"D:/workspace/src/tongue-train/configs/phone_split.json")
OUT = Path(r"D:/workspace/src/tongue-train/out/per_source.md")
TARGET_FPR = 0.05


def load(tag_or_path: str):
    p = Path(tag_or_path)
    if not p.suffix:
        p = Path(r"D:/workspace/src/tongue-train/out") / tag_or_path / "model.pt"
    ck = torch.load(p, map_location=DEV)
    cfg = ck.get("cfg") or {}
    net = TongueNet(backbone=cfg.get("backbone", "resnet50"),
                    with_pale=bool(cfg.get("pale_head", False))).to(DEV)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, int(cfg.get("size", 224)), p.parent.name


def probs(net, rows, size, keys):
    dl = DataLoader(TongueDataset(rows, False, size, preload=True),
                    batch_size=64, shuffle=False)
    out = {k: [] for k in keys}
    with torch.no_grad():
        for x, _ in dl:
            o = net(x.to(DEV))
            for k in keys:
                out[k].extend(torch.sigmoid(o[f"bin:{k}"]).cpu().tolist())
    return {k: np.array(v) for k, v in out.items()}


def axis_preds(net, rows, size):
    dl = DataLoader(TongueDataset(rows, False, size, preload=True),
                    batch_size=64, shuffle=False)
    out = {a: [] for a in AXES}
    with torch.no_grad():
        for x, _ in dl:
            o = net(x.to(DEV))
            for a in AXES:
                out[a].extend(o[f"axis:{a}"].argmax(1).cpu().tolist())
    return {k: np.array(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes-ckpt", default="v17_tdx")
    ap.add_argument("--shape-ckpt", default="v24_shape_only")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    _, _, te = split(build_samples(cfg), cfg)
    subj = set(json.loads(SPLIT.read_text(encoding="utf-8"))["test_subjects"])
    axis_sets = {
        "百度": [s for s in te if s.source == "baidu"],
        "TMC": [s for s in te if s.source == "tmc"],
        "TongueDx": from_tonguedx(only_ids=tonguedx_test_ids()),
    }
    shape_sets = {
        "手机留出": [s for s in from_train4(T4, phone=True)
                     if Path(s.path).stem.split("_")[0] in subj],
        "TMC": [s for s in te if s.source == "tmc"],
        "TongueDx": from_tonguedx(only_ids=tonguedx_test_ids()),
    }

    ax_net, ax_size, ax_tag = load(args.axes_ckpt)
    sh_net, sh_size, sh_tag = load(args.shape_ckpt)

    L = ["# 分来源指标\n",
         f"- 四轴模型：`{ax_tag}`（{ax_size}）",
         f"- 舌形模型：`{sh_tag}`（{sh_size}）",
         f"- 舌形召回为 {TARGET_FPR:.0%} FPR 交叉拟合（K=5）\n",
         "## 一、四轴（按来源）\n"]

    for name, rows in axis_sets.items():
        if not rows:
            continue
        pred = axis_preds(ax_net, rows, ax_size)
        L.append(f"### {name}（{len(rows)} 张）\n")
        L.append("| 轴 | 准确率 | n |\n|---|---|---|")
        for a in AXES:
            y = np.array([s.axes[a] if s.axes[a] is not None else -100
                          for s in rows])
            keep = y != -100
            if keep.sum() == 0:
                L.append(f"| {a} | — | 0 |")
                continue
            L.append(f"| {a} | {(pred[a][keep] == y[keep]).mean():.3f} | {int(keep.sum())} |")
        L.append("")

    L.append("\n### 舌色逐类召回（最容易被整体均值掩盖的部分）\n")
    L.append("| 来源 | 舌淡红 | 舌淡 | 舌红 | 舌绛 | 舌青紫 |\n|---|---|---|---|---|---|")
    for name, rows in axis_sets.items():
        pred = axis_preds(ax_net, rows, ax_size)
        y = np.array([s.axes["color"] if s.axes["color"] is not None else -100
                      for s in rows])
        cells = []
        for i in range(len(AXES["color"])):
            msk = y == i
            cells.append(f"{(pred['color'][msk] == i).mean():.2f}({int(msk.sum())})"
                         if msk.sum() else "—")
        L.append(f"| {name} | " + " | ".join(cells) + " |")

    L.append("\n## 二、舌形（按来源，5% FPR 召回 / AUROC）\n")
    atoms = ("L1-T007", "L1-T008", "L1-T009", "L1-T010")
    L.append("| 来源 | " + " | ".join(ATOM_NAME[a] for a in atoms) + " |")
    L.append("|---|" + "---|" * len(atoms))
    for name, rows in shape_sets.items():
        P = probs(sh_net, rows, sh_size, atoms)
        cells = []
        for a in atoms:
            y = np.array([s.bins[a] for s in rows if s.bins[a] is not None])
            if len(set(y)) < 2:
                cells.append("—")
                continue
            rng = np.random.default_rng(1)
            r, _ = cross_fit(y, P[a], TARGET_FPR, rng)
            cells.append(f"{r:.0%} / {roc_auc_score(y, P[a]):.3f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")

    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n已写 {args.out}")


if __name__ == "__main__":
    main()
