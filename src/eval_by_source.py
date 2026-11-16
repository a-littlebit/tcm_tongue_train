# -*- coding: utf-8 -*-
"""按来源拆分评估：同一批测试集里，百度集与 TMC 各自的表现。

    python src/eval_by_source.py --ckpt-dir out/v4

合并多个来源训练后，"整体准确率"可能被样本多的来源主导。这个脚本把
测试集按 source 拆开，判断模型究竟是两边都行，还是只在大来源上过拟合。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from data import TongueDataset, build_samples, collate
from model import TongueNet
from schema import ATOM_NAME, AXES, BINARIES
from train import Cfg, split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--sources", default="baidu,tmc,train4")
    args = ap.parse_args()

    d = Path(args.ckpt_dir)
    cfg = Cfg(sources=tuple(s.strip() for s in args.sources.split(",")))
    # 训练尺寸必须跟 checkpoint 一致：metrics.json 里记了
    mp = d / "metrics.json"
    if mp.exists():
        _m = json.loads(mp.read_text(encoding="utf-8"))
        cfg.size = int(_m.get("size", 224))
        cfg.roi = str(_m.get("roi", "none") or "none")
    print(f"推理尺寸 {cfg.size} / ROI={cfg.roi}")
    samples = build_samples(cfg)
    _, _, te = split(samples, cfg)
    print(f"测试集 {len(te)} 条：{ {s: sum(1 for x in te if x.source == s) for s in cfg.sources} }")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(d / "model.pt", map_location=device)
    model = TongueNet().to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    dl = DataLoader(TongueDataset(te, False, cfg.size, preload=True,
                                  roi=cfg.roi),
                    batch_size=64, shuffle=False, collate_fn=collate)
    preds: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        offset = 0
        for x, tg in dl:
            out = model(x.to(device))
            for ax in AXES:
                p = out[f"axis:{ax}"].argmax(1).cpu().tolist()
                for i, v in enumerate(p):
                    preds[te[offset + i].source][ax].append((int(tg[ax][i]), v))
            for a in BINARIES:
                p = (torch.sigmoid(out[f"bin:{a}"]) >= 0.5).long().cpu().tolist()
                for i, v in enumerate(p):
                    preds[te[offset + i].source][a].append((float(tg[a][i]), v))
            offset += len(x)

    for src in cfg.sources:
        if src not in preds:
            continue
        print(f"\n=== {src} ===")
        for ax in AXES:
            rows = [r for r in preds[src][ax] if r[0] != -100]
            if not rows:
                continue
            y = np.array([r[0] for r in rows])
            p = np.array([r[1] for r in rows])
            print(f"  {ax:11s} acc {(y == p).mean():.3f} 宏F1 "
                  f"{f1_score(y, p, average='macro', zero_division=0):.3f} n={len(y)}")
        for a in BINARIES:
            rows = [r for r in preds[src][a] if r[0] >= 0]
            if len(rows) < 20:
                continue
            y = np.array([r[0] for r in rows])
            p = np.array([r[1] for r in rows])
            if len(set(y)) < 2:
                continue
            print(f"  {ATOM_NAME[a]:8s} P {precision_score(y, p, zero_division=0):.3f} "
                  f"R {recall_score(y, p, zero_division=0):.3f} "
                  f"F1 {f1_score(y, p, zero_division=0):.3f} "
                  f"n={len(y)} 正 {int(y.sum())}")


if __name__ == "__main__":
    main()
