# -*- coding: utf-8 -*-
"""跨来源评估：同一个模型在四处来源上的 FPR / 召回 / AP。

用途是回答"加了一份新数据，到底改善了哪个域"：
  - TongueDx 官方 test（895 受试者，手机/笔电自然场景）
  - 手机批留出半区（train4 手机竖拍，受试者级切分）
  - TMC 测试集（临床相机）
  - 百度集（只有文件名阳性，无法算 FPR，只看"正常图会不会误报"）

    python src/eval_cross_source.py --ckpts v16_phone,v17_tonguedx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from data import (TongueDataset, build_samples, from_tonguedx, from_train4,
                  tonguedx_test_ids)
from model import TongueNet
from schema import ATOM_NAME, BINARIES
from train import Cfg, split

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


def sets():
    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    _, _, te = split(build_samples(cfg), cfg)
    subj = set(json.loads(SPLIT.read_text(encoding="utf-8"))["test_subjects"])
    return {
        "TongueDx test": from_tonguedx(only_ids=tonguedx_test_ids()),
        "手机留出半区": [s for s in from_train4(T4, phone=True)
                   if Path(s.path).stem.split("_")[0] in subj],
        "TMC test": [s for s in te if s.source == "tmc"],
    }


def labels(rows):
    y = {}
    for a in BINARIES:
        vals = [s.bins[a] for s in rows]
        if any(v is None for v in vals):
            continue
        y[a] = np.array(vals, dtype=int)
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="v16_phone")
    ap.add_argument("--target", type=float, default=0.05)
    args = ap.parse_args()

    data = sets()
    models = {t.strip(): OUT / t.strip() for t in args.ckpts.split(",")
              if (OUT / t.strip() / "model.pt").exists()}

    for name, rows in data.items():
        y = labels(rows)
        if not rows or not y:
            continue
        print()
        print("=" * 78)
        print(f"{name}（{len(rows)} 张）")
        P = {}
        for tag, d in models.items():
            m, size = load(d)
            P[tag] = probs(m, rows, size)
            del m
            torch.cuda.empty_cache()

        head = f"{'原子':8s}{'正/负':>11s}"
        for tag in P:
            head += f"{tag:>28s}"
        print(head + "   （每格：阈值 / 召回 / AP）")

        for a, yy in y.items():
            pos, neg = int((yy == 1).sum()), int((yy == 0).sum())
            line = f"{ATOM_NAME[a]:8s}{pos:5d}/{neg:<5d}"
            for tag, p in P.items():
                thr = float(np.quantile(p[a][yy == 0], 1 - args.target)) if neg else 1.0
                rec = float((p[a] >= thr)[yy == 1].mean()) if pos else 0.0
                ap_ = average_precision_score(yy, p[a])
                line += f"{f'{thr:.3f} / {rec:.0%} / {ap_:.3f}':>28s}"
            print(line)

        clean = [i for i in range(len(rows)) if all(y[a][i] == 0 for a in y)]
        if clean:
            cells = []
            for tag, p in P.items():
                thrs = {a: float(np.quantile(p[a][y[a] == 0], 1 - args.target))
                        for a in y}
                rate = np.mean([any(p[a][i] >= thrs[a] for a in y) for i in clean])
                cells.append(f"{tag} {rate:.1%}")
            print(f"  └ 全阴性 {len(clean)} 张，按各自标定阈值至少冒一个假舌形："
                  + " | ".join(cells))


if __name__ == "__main__":
    main()
