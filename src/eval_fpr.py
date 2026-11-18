# -*- coding: utf-8 -*-
"""舌形头的误报率（FPR）实测。

为什么要单独测：默认关掉 --tongue-shape 的理由是"见过 0.99 的假阳性"，
那是两三个样本的个例。这里在**标注完整**（没标即没有）的数据上量化：

  - TMC 测试集：21 类完整标注，患病率接近自然（齿痕 16%、裂纹 25%）
  - train4 测试集：仅有齿痕/裂纹/瘀点/瘀斑四项
  - 手机批 3,311 张：训练时整批排除，标注同样完整

对每个原子给出 TN/FP 与 FPR，并扫一遍阈值，看"提高阈值"能不能
既压住误报又不把召回打死——这决定 --tongue-shape 能不能默认开。

    python src/eval_fpr.py
"""
from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import TongueDataset, build_samples, from_train4
from model import TongueNet
from schema import ATOM_NAME, BINARIES
from train import Cfg, split

T4 = Path(r"D:/workspace/src/tcm/model/tongue")
OUT = Path(r"D:/workspace/src/tongue-train/out")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THRS = (0.5, 0.7, 0.8, 0.9, 0.95)


def load(d: Path):
    ck = torch.load(d / "model.pt", map_location=DEV)
    m = TongueNet().to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, int((ck.get("cfg") or {}).get("size", 224))


@torch.inference_mode()
def probs_of(model, samples, size: int) -> dict[str, np.ndarray]:
    ds = TongueDataset(samples, False, size, preload=True)
    dl = DataLoader(ds, batch_size=64, shuffle=False)
    out = {a: [] for a in BINARIES}
    for x, _ in dl:
        o = model(x.to(DEV))
        for a in BINARIES:
            out[a] += torch.sigmoid(o[f"bin:{a}"]).cpu().tolist()
    return {a: np.array(v) for a, v in out.items()}


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = p >= thr
    pos = y == 1
    neg = y == 0
    tp = int((pred & pos).sum())
    fp = int((pred & neg).sum())
    fn = int((~pred & pos).sum())
    tn = int((~pred & neg).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fpr": fp / max(1, fp + tn),
        "recall": tp / max(1, tp + fn),
        "precision": tp / max(1, tp + fp),
    }


def main() -> None:
    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    samples = build_samples(cfg)
    _, _, te = split(samples, cfg)
    groups = {
        "TMC 测试集": [s for s in te if s.source == "tmc"],
        "train4 测试集": [s for s in te if s.source == "train4"],
        "手机批": from_train4(T4, phone=True),
    }

    m224, s224 = load(OUT / "v5_nophone")
    m384, s384 = load(OUT / "v8_384")

    for tag, rows in groups.items():
        if not rows:
            continue
        print(f"\n{'=' * 74}\n{tag}（{len(rows)} 张）")
        p224 = probs_of(m224, rows, s224)
        p384 = probs_of(m384, rows, s384)

        # 与线上一致：齿痕/瘀斑用 384，其余舌形用两者平均
        merged = {}
        for a in BINARIES:
            # 与线上一致：齿痕/瘀斑用 384，其余舌形用两者平均
            merged[a] = (p384[a] if a in ("L1-T007", "L1-T010")
                         else (p224[a] + p384[a]) / 2)

        print(f"{'原子':8s}{'正/负':>10s}{'FPR@.5':>9s}{'FPR@.9':>9s}"
              f"{'FPR@.95':>9s}{'召回@.5':>9s}{'召回@.9':>9s}{'精确@.5':>9s}")
        for a in BINARIES:
            y = np.array([s.bins[a] if s.bins[a] is not None else -1 for s in rows])
            keep = y >= 0
            if keep.sum() == 0 or len(set(y[keep])) < 2:
                continue
            y, p = y[keep], merged[a][keep]
            r5, r9, r95 = (metrics(y, p, t) for t in (0.5, 0.9, 0.95))
            pos, neg = int((y == 1).sum()), int((y == 0).sum())
            print(f"{ATOM_NAME[a]:8s}{pos:5d}/{neg:<5d}{r5['fpr']:8.1%}"
                  f"{r9['fpr']:9.1%}{r95['fpr']:9.1%}"
                  f"{r5['recall']:9.1%}{r9['recall']:9.1%}{r5['precision']:9.1%}")

    # 阈值扫描：以 FPR 与召回同时可接受为准，给出建议阈值
    print(f"\n{'=' * 74}\n阈值扫描（手机批，FPR / 召回）")
    phone = groups["手机批"]
    p224 = probs_of(m224, phone, s224)
    p384 = probs_of(m384, phone, s384)
    for a in BINARIES:
        y = np.array([s.bins[a] if s.bins[a] is not None else -1 for s in phone])
        keep = y >= 0
        if keep.sum() == 0 or len(set(y[keep])) < 2:
            continue
        y = y[keep]
        p = (p384[a] if a in ("L1-T007", "L1-T010")
             else (p224[a] + p384[a]) / 2)[keep]
        cells = []
        for t in THRS:
            m = metrics(y, p, t)
            cells.append(f"{m['fpr']:.1%}/{m['recall']:.0%}")
        print(f"  {ATOM_NAME[a]:8s}" + "".join(f"{c:>14s}" for c in cells))
    print("  （列顺序：" + "、".join(f"{t}" for t in THRS) + "；每格为 FPR/召回）")


if __name__ == "__main__":
    main()
