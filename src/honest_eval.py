# -*- coding: utf-8 -*-
"""口径诚实化的舌形评估：交叉拟合阈值 + AUROC + bootstrap CI。

原口径的问题（`calib_threshold.py` / 文档 §21.2 等）：
在**同一批负样本**上取分位定阈值，再用这个阈值在同一批正例上报召回。
等于用答案调参数，报出来的是**上界**。

这里改成 K 折交叉拟合：
  负样本切 5 折 → 用其余 4 折定阈值 → 在这 1 折上验 FPR、在全部正例上报召回
  5 折各得一个阈值与召回，取均值；FPR 应当接近目标值（否则说明标定不稳）

同时给：
  - AUROC（患病率无关，跨来源可比；AP 受患病率影响，不能横比）
  - AP
  - 三者都带 bootstrap 95% CI（对正负样本分别重采样）

    python src/honest_eval.py --ckpt ../out/v17_tdx/model.pt --sets phone,tmc,tonguedx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from data import (TongueDataset, build_samples, from_tonguedx, from_train4,
                  tonguedx_test_ids)
from model import TongueNet
from schema import ATOM_NAME, BINARIES
from train import Cfg, split

T4 = Path(r"D:/workspace/src/tcm/model/tongue")
SPLIT = Path(r"D:/workspace/src/tongue-train/configs/phone_split.json")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
K = 5
B = 200


def load(ckpt: Path):
    ck = torch.load(ckpt, map_location=DEV)
    m = TongueNet().to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, int((ck.get("cfg") or {}).get("size", 224))


@torch.inference_mode()
def probs(model, rows, size) -> dict[str, np.ndarray]:
    dl = DataLoader(TongueDataset(rows, False, size, preload=True),
                    batch_size=64, shuffle=False)
    out = {a: [] for a in BINARIES}
    for x, _ in dl:
        r = model(x.to(DEV))
        for a in BINARIES:
            out[a] += torch.sigmoid(r[f"bin:{a}"]).cpu().tolist()
    return {a: np.array(v) for a, v in out.items()}


def datasets(which: set[str]):
    out = {}
    if "tmc" in which or "train4" in which:
        cfg = Cfg(sources=("baidu", "tmc", "train4"))
        _, _, te = split(build_samples(cfg), cfg)
        if "tmc" in which:
            out["tmc"] = [s for s in te if s.source == "tmc"]
        if "train4" in which:
            out["train4"] = [s for s in te if s.source == "train4"]
    if "phone" in which:
        subj = set(json.loads(SPLIT.read_text(encoding="utf-8"))["test_subjects"])
        out["phone"] = [s for s in from_train4(T4, phone=True)
                        if Path(s.path).stem.split("_")[0] in subj]
    if "tonguedx" in which:
        out["tonguedx"] = from_tonguedx(only_ids=tonguedx_test_ids())
    return out


def cross_fit(y: np.ndarray, p: np.ndarray, target: float, rng) -> tuple[float, float]:
    """返回 (交叉拟合后的召回均值, 平均实际 FPR)。"""
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) < K:
        return float("nan"), float("nan")
    idx = rng.permutation(len(neg))
    folds = np.array_split(idx, K)
    recs, fprs = [], []
    for k in range(K):
        hold = folds[k]
        rest = np.concatenate([folds[j] for j in range(K) if j != k])
        thr = float(np.quantile(neg[rest], 1 - target))
        recs.append(float((pos >= thr).mean()))
        fprs.append(float((neg[hold] >= thr).mean()))
    return float(np.mean(recs)), float(np.mean(fprs))


def boot(y: np.ndarray, p: np.ndarray, target: float, rng) -> dict:
    """bootstrap：正负样本分别重采样，重跑整套流程。"""
    recs, aus, aps, fprs = [], [], [], []
    pos_i = np.where(y == 1)[0]
    neg_i = np.where(y == 0)[0]
    for _ in range(B):
        bp = rng.choice(pos_i, len(pos_i), replace=True)
        bn = rng.choice(neg_i, len(neg_i), replace=True)
        ii = np.concatenate([bp, bn])
        yy, pp = y[ii], p[ii]
        if len(set(yy)) < 2:
            continue
        r, f = cross_fit(yy, pp, target, rng)
        if np.isnan(r):
            continue
        recs.append(r)
        fprs.append(f)
        aus.append(roc_auc_score(yy, pp))
        aps.append(average_precision_score(yy, pp))
    def ci(v):
        v = np.array(v)
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    return {"recall": ci(recs), "auroc": ci(aus), "ap": ci(aps),
            "fpr": float(np.mean(fprs)) if fprs else float("nan")}


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--ckpt", default=r"D:/workspace/src/tongue-train/out/v17_tdx/model.pt")
    ap_.add_argument("--sets", default="phone,tmc,tonguedx")
    ap_.add_argument("--target", type=float, default=0.05)
    args = ap_.parse_args()

    m, size = load(Path(args.ckpt))
    which = {s.strip() for s in args.sets.split(",")}
    data = datasets(which)

    print(f"模型 {Path(args.ckpt).parent.name}  目标 FPR {args.target:.0%}  "
          f"K={K} 折交叉拟合, bootstrap B={B}")
    print("注：AUROC 可跨来源比较；AP 受患病率影响，不能横比\n")

    for name, rows in data.items():
        y_all = {}
        for a in BINARIES:
            vals = [s.bins[a] for s in rows]
            if any(v is None for v in vals):
                continue
            y_all[a] = np.array(vals, dtype=int)
        if not y_all:
            continue
        P = probs(m, rows, size)
        print(f"===== {name}（{len(rows)} 张）=====")
        print(f"{'原子':8s}{'正/负':>11s}{'召回@5%(交叉拟合)':>20s}"
              f"{'实测FPR':>9s}{'AUROC':>16s}{'AP':>16s}")
        for a, y in y_all.items():
            if len(set(y)) < 2:
                continue
            rng = np.random.default_rng(20261117)
            r0, f0 = cross_fit(y, P[a], args.target, rng)
            ci = boot(y, P[a], args.target, rng)
            pos, neg = int(y.sum()), int((y == 0).sum())
            print(f"{ATOM_NAME[a]:8s}{pos:5d}/{neg:<5d}"
                  f"{r0:9.0%} [{ci['recall'][0]:.0%},{ci['recall'][1]:.0%}]"
                  f"{f0:9.0%}"
                  f"{roc_auc_score(y, P[a]):8.3f} [{ci['auroc'][0]:.2f},{ci['auroc'][1]:.2f}]"
                  f"{average_precision_score(y, P[a]):8.3f} [{ci['ap'][0]:.2f},{ci['ap'][1]:.2f}]")
        print()


if __name__ == "__main__":
    main()
