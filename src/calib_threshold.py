# -*- coding: utf-8 -*-
"""按「同等误报预算」比较两个模型：固定 FPR，看谁召回高。

阈值 0.5/0.9 这类绝对值没有可比性——模型的分数分布不同，同一个阈值
对应的误报率可能差一个数量级。真正该问的是：**在同样的假阳性代价下，
谁查得更全**。所以这里在留出半区的负样本上标定阈值（如 FPR≤5%），
再用该阈值报召回。

    python src/calib_threshold.py --ckpts v8_384,v16_phone --target 0.05
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from data import TongueDataset, from_train4
from model import TongueNet
from schema import ATOM_NAME, BINARIES

T4 = Path(r"D:/workspace/src/tcm/model/tongue")
OUT = Path(r"D:/workspace/src/tongue-train/out")
SPLIT = Path(r"D:/workspace/src/tongue-train/configs/phone_split.json")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(d: Path):
    ck = torch.load(d / "model.pt", map_location=DEV)
    m = TongueNet().to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, int((ck.get("cfg") or {}).get("size", 224))


@torch.inference_mode()
def probs(model, rows, size):
    dl = DataLoader(TongueDataset(rows, False, size, preload=True),
                    batch_size=64, shuffle=False)
    out = {a: [] for a in BINARIES}
    for x, _ in dl:
        r = model(x.to(DEV))
        for a in BINARIES:
            out[a] += torch.sigmoid(r[f"bin:{a}"]).cpu().tolist()
    return {a: np.array(v) for a, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="v8_384,v16_phone")
    ap.add_argument("--target", type=float, default=0.05,
                    help="允许的假阳性率（在负样本上标定阈值）")
    args = ap.parse_args()

    subj = set(json.loads(SPLIT.read_text(encoding="utf-8"))["test_subjects"])
    rows = [s for s in from_train4(T4, phone=True)
            if Path(s.path).stem.split("_")[0] in subj]
    y = {}
    for a in BINARIES:
        vals = [s.bins[a] for s in rows]
        if any(v is None for v in vals):
            continue
        y[a] = np.array(vals, dtype=int)

    results = {}
    for tag in args.ckpts.split(","):
        tag = tag.strip()
        d = OUT / tag
        if not (d / "model.pt").exists():
            continue
        m, size = load(d)
        results[tag] = probs(m, rows, size)
        del m
        torch.cuda.empty_cache()

    print(f"留出半区 {len(rows)} 张；目标 FPR ≤ {args.target:.0%}\n")
    print(f"{'原子':8s}{'正/负':>12s}" + "".join(f"{t:>24s}" for t in results)
          + "   （每格：阈值 / FPR / 召回 / AP）")
    for a, yy in y.items():
        pos, neg = int((yy == 1).sum()), int((yy == 0).sum())
        line = f"{ATOM_NAME[a]:8s}{pos:6d}/{neg:<6d}"
        for tag, p in results.items():
            # 在负样本分数上取分位，得到满足目标 FPR 的阈值
            thr = float(np.quantile(p[a][yy == 0], 1 - args.target))
            pred = p[a] >= thr
            fpr = float((pred & (yy == 0)).mean() * 1)  # 占负样本比例
            fpr = float(pred[yy == 0].mean()) if neg else 0.0
            rec = float(pred[yy == 1].mean()) if pos else 0.0
            score = average_precision_score(yy, p[a])
            line += f"{f'{thr:.3f} / {fpr:.0%} / {rec:.0%} / {score:.3f}':>24s}"
        print(line)

    # 全阴性图上"至少冒一个假舌形"：按标定阈值算
    clean = [i for i in range(len(rows)) if all(y[a][i] == 0 for a in y)]
    if clean:
        print()
        print(f"全阴性图 {len(clean)} 张，按上面的标定阈值：")
        for tag, p_ in results.items():
            thrs = {a: float(np.quantile(p_[a][y[a] == 0], 1 - args.target))
                    for a in y}
            rate = np.mean([any(p_[a][i] >= thrs[a] for a in y) for i in clean])
            print(f"  {tag}: 至少一个假舌形 {rate:.1%}"
                  + "  " + "、".join(f"{ATOM_NAME[a]}>{thrs[a]:.3f}" for a in y))


if __name__ == "__main__":
    main()
