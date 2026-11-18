# -*- coding: utf-8 -*-
"""在验证集上决定「每个头用哪个模型」，再在测试集/手机批上报告。

为什么必须这样做：上一轮 dual_probe 的 oracle 列是在测试集上挑最好的，
那是作弊。这里改成在 val 划分上选，测试与手机批只用于报告。

    python src/select_by_val.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import TongueDataset, build_samples, from_train4
from model import TongueNet
from schema import ATOM_NAME, AXES, BINARIES
from train import Cfg, split

T4 = Path(r"D:/workspace/src/tcm/model/tongue")
OUT = Path(r"D:/workspace/src/tongue-train/out")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAND = [("v5_224", OUT / "v5_nophone"), ("v8_384", OUT / "v8_384")]


def load(d: Path):
    ck = torch.load(d / "model.pt", map_location=DEV)
    m = TongueNet().to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    size = int((ck.get("cfg") or {}).get("size", 224))
    roi = str((ck.get("cfg") or {}).get("roi", "none") or "none")
    return m, size, roi


@torch.no_grad()
def probs_of(model, samples, size, roi):
    ds = TongueDataset(samples, False, size, preload=True, roi=roi)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    ax = {a: [] for a in AXES}
    bn = {a: [] for a in BINARIES}
    for x, _ in dl:
        o = model(x.to(DEV))
        for a in AXES:
            ax[a] += torch.softmax(o[f"axis:{a}"], 1).cpu().tolist()
        for a in BINARIES:
            bn[a] += torch.sigmoid(o[f"bin:{a}"]).cpu().tolist()
    del ds
    torch.cuda.empty_cache()
    return ax, bn


def labels(samples):
    ax = {a: np.array([s.axes[a] if s.axes[a] is not None else -100
                       for s in samples]) for a in AXES}
    bn = {a: np.array([s.bins[a] if s.bins[a] is not None else -1
                       for s in samples]) for a in BINARIES}
    return ax, bn


def main() -> None:
    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    samples = build_samples(cfg)
    tr, va, te = split(samples, cfg)
    print(f"val {len(va)} / test {len(te)}")
    ax_y_va, bn_y_va = labels(va)
    ax_y_te, bn_y_te = labels(te)

    P_va, P_te = {}, {}
    for tag, d in CAND:
        m, size, roi = load(d)
        print(f"跑 {tag} size={size} roi={roi}", flush=True)
        P_va[tag] = probs_of(m, va, size, roi)
        P_te[tag] = probs_of(m, te, size, roi)
        del m
        torch.cuda.empty_cache()

    # 候选策略：单 224 / 单 384 / 两者平均
    def getax(P, tag, atom_or_axis, avg=False):
        if avg:
            return (np.array(P["v5_224"][0][atom_or_axis])
                    + np.array(P["v8_384"][0][atom_or_axis])) / 2
        return np.array(P[tag][0][atom_or_axis])

    def getbin(P, tag, atom, avg=False):
        if avg:
            return (np.array(P["v5_224"][1][atom])
                    + np.array(P["v8_384"][1][atom])) / 2
        return np.array(P[tag][1][atom])

    def axis_score(P, key, axis, y, avg=False):
        keep = y != -100
        if keep.sum() == 0:
            return None
        p = getax(P, key, axis, avg).argmax(1)
        return float((p[keep] == y[keep]).mean())

    def bin_score(P, key, a, y, avg=False):
        keep = y >= 0
        if keep.sum() == 0 or len(set(y[keep])) < 2:
            return None
        p = getbin(P, key, a, avg) >= 0.5
        return f1_score(y[keep], p[keep], zero_division=0)

    choice: dict[str, str] = {}
    print("\n=== 验证集选型 ===")
    for ax in AXES:
        cands = {"v5_224": axis_score(P_va, "v5_224", ax, ax_y_va[ax]),
                 "v8_384": axis_score(P_va, "v8_384", ax, ax_y_va[ax]),
                 "avg": axis_score(P_va, "v5_224", ax, ax_y_va[ax], avg=True)}
        cands = {k: v for k, v in cands.items() if v is not None}
        if not cands:
            continue
        best = max(cands, key=cands.get)
        choice[ax] = best
        print(f"  {ax:11s} " + "  ".join(f"{k}={v:.3f}" for k, v in cands.items())
              + f"  → {best}")
    for a in BINARIES:
        cands = {"v5_224": bin_score(P_va, "v5_224", a, bn_y_va[a]),
                 "v8_384": bin_score(P_va, "v8_384", a, bn_y_va[a]),
                 "avg": bin_score(P_va, "v5_224", a, bn_y_va[a], avg=True)}
        cands = {k: v for k, v in cands.items() if v is not None}
        if not cands:
            continue
        best = max(cands, key=cands.get)
        choice[a] = best
        print(f"  {ATOM_NAME[a]:8s} " + "  ".join(f"{k}={v:.3f}" for k, v in cands.items())
              + f"  → {best}")

    print("\n=== 用该选型在测试集上报告 ===")
    tot_ax = [axis_score(P_te, choice[ax], ax, ax_y_te[ax],
                         avg=(choice[ax] == "avg"))
              if choice.get(ax) else None for ax in AXES]
    for ax, v in zip(AXES, tot_ax):
        if v is not None:
            print(f"  {ax:11s} {v:.3f}  (用 {choice[ax]})")

    # 手机批：用上一轮存下的概率，核对选型在跨设备上是否仍成立
    f = OUT / "dual_probs.npz"
    if f.exists():
        d = np.load(f)
        phone = from_train4(T4, phone=True)
        gy = {a: np.array([s.bins[a] for s in phone]) for a in BINARIES}
        print("\n=== 手机批（跨设备，训练未见）===")
        for a in BINARIES:
            if a not in choice:
                continue
            y = gy[a]
            if len(set(y)) < 2:
                continue
            def f1_of(key, avg=False):
                p = ((d[f"v5_224_{a}"] + d[f"v8_384_{a}"]) / 2
                     if avg else d[f"{key}_{a}"]) >= 0.5
                return f1_score(y, p, zero_division=0)
            vals = {"v5_224": f1_of("v5_224"), "v8_384": f1_of("v8_384"),
                    "avg": f1_of("x", avg=True)}
            chosen = vals[choice[a]]
            print(f"  {ATOM_NAME[a]:8s} 选 {choice[a]:7s} → {chosen:.3f} "
                  f"(对照 v5 {vals['v5_224']:.3f} / v8 {vals['v8_384']:.3f} "
                  f"/ avg {vals['avg']:.3f})")


if __name__ == "__main__":
    main()
