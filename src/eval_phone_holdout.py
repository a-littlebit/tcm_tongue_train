# -*- coding: utf-8 -*-
"""在「手机批留出半区」上评估，并按来源对比多个模型。

留出半区按受试者切分（configs/phone_split.json），与训练半区无重叠，
所以它既是跨设备测试、也不是同一张脸。

    python src/eval_phone_holdout.py --ckpts v8_384,v16_phone

输出每原子的 FPR / 召回 / 精确，以及最关键的「全阴性图至少冒一个假舌形」。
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


def holdout() -> list:
    subj = set(json.loads(SPLIT.read_text(encoding="utf-8"))["test_subjects"])
    rows = [s for s in from_train4(T4, phone=True)
            if Path(s.path).stem.split("_")[0] in subj]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="v8_384,v16_phone")
    args = ap.parse_args()

    rows = holdout()
    print(f"留出半区 {len(rows)} 张（受试者级切分，与训练半区无重叠）")
    y = {}
    for a in BINARIES:
        vals = [s.bins[a] for s in rows]
        if any(v is None for v in vals):
            continue                      # 该原子在这批上未标注
        y[a] = np.array(vals, dtype=int)
    labeled = list(y)

    results = {}
    for tag in args.ckpts.split(","):
        tag = tag.strip()
        d = OUT / tag
        if not (d / "model.pt").exists():
            print(f"[跳过] {tag} 没有 model.pt")
            continue
        m, size = load(d)
        p = probs(m, rows, size)
        results[tag] = p
        del m
        torch.cuda.empty_cache()

    # 阈值无关的判别力：PR-AUC / ROC-AUC，用来判断"是真的学到了"还是"只是把边界挪了"
    print()
    print("===== 判别力（与阈值无关）=====")
    head = f"{'原子':8s}{'正/负':>12s}"
    for tag in results:
        head += f"{tag:>18s}"
    print(head + "   （每格 AP / AUC）")
    for a in labeled:
        yy = y[a]
        pos, neg = int((yy == 1).sum()), int((yy == 0).sum())
        line = f"{ATOM_NAME[a]:8s}{pos:6d}/{neg:<6d}"
        for tag, p in results.items():
            ap = average_precision_score(yy, p[a])
            auc = roc_auc_score(yy, p[a])
            line += f"{f'{ap:.3f} / {auc:.3f}':>18s}"
        print(line)

    for thr in (0.5, 0.8, 0.9):
        print(f"\n===== 阈值 {thr} =====")
        head = f"{'原子':8s}{'正/负':>12s}"
        for tag in results:
            head += f"{tag + ' FPR/召回':>22s}"
        print(head)
        for a in labeled:
            yy = y[a]
            pos, neg = int((yy == 1).sum()), int((yy == 0).sum())
            line = f"{ATOM_NAME[a]:8s}{pos:6d}/{neg:<6d}"
            for tag, p in results.items():
                pred = p[a] >= thr
                fp = int((pred & (yy == 0)).sum())
                tp = int((pred & (yy == 1)).sum())
                fpr = fp / max(1, neg)
                rec = tp / max(1, pos)
                line += f"{f'{fpr:.1%} / {rec:.0%}':>22s}"
            print(line)

        clean = [i for i in range(len(rows)) if all(y[a][i] == 0 for a in labeled)]
        if clean:
            cells = []
            for tag, p in results.items():
                anypos = np.mean([any(p[a][i] >= thr for a in labeled) for i in clean])
                cells.append(f"{tag} {anypos:.1%}")
            print(f"  └ 全阴性图（{len(clean)} 张）至少冒一个假舌形：" + " | ".join(cells))


if __name__ == "__main__":
    main()
