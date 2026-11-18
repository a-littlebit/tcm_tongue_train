# -*- coding: utf-8 -*-
"""双分辨率组合探针：224 与 384 两个模型能不能取长补短。

动机（手机批 F1）：
    齿痕   裂纹   瘀点   瘀斑   腻否(域内)
224  .425  .846  .580  .146  .799
384  .645  .795  .629  .200  .760
448  .690  .754  .634  .168  .728
没有单一配置全赢。这里测两件事：
  1) 概率平均（224+384）：能不能两头都不丢
  2) 按原子选（oracle）：上界是多少，值不值得做选择逻辑

注意：oracle 那一列是在测试集上挑的，**只能当上界参考**，不能当结果。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import TongueDataset, build_samples, from_train4
from model import TongueNet
from schema import ATOM_NAME, AXES, BINARIES
from train import Cfg, split

T4 = Path(r"D:/workspace/src/tcm/model/tongue")
OUT = Path(r"D:/workspace/src/tongue-train/out")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = [
    ("v5_224", OUT / "v5_nophone", 224, "none"),
    ("v8_384", OUT / "v8_384", 384, "none"),
    ("v10_384c", OUT / "v10_384_center", 384, "center"),
]


def load(ckpt_dir: Path):
    ck = torch.load(ckpt_dir / "model.pt", map_location=DEV)
    m = TongueNet().to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    size = int((ck.get("cfg") or {}).get("size", 224))
    roi = str((ck.get("cfg") or {}).get("roi", "none") or "none")
    return m, size, roi


@torch.no_grad()
def probs_of(model, samples, size: int, roi: str):
    ds = TongueDataset(samples, False, size, preload=True, roi=roi)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    axes: dict[str, list] = {a: [] for a in AXES}
    bins: dict[str, list] = {a: [] for a in BINARIES}
    for x, _ in dl:
        o = model(x.to(DEV))
        for a in AXES:
            axes[a] += torch.softmax(o[f"axis:{a}"], 1).cpu().tolist()
        for a in BINARIES:
            bins[a] += torch.sigmoid(o[f"bin:{a}"]).cpu().tolist()
    del ds
    torch.cuda.empty_cache()
    return axes, bins


def main() -> None:
    phone = from_train4(T4, phone=True)
    gy = {a: np.array([s.bins[a] for s in phone]) for a in BINARIES}

    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    samples = build_samples(cfg)
    _, _, te = split(samples, cfg)
    ty = {a: np.array([s.bins[a] if s.bins[a] is not None else -1 for s in te])
          for a in BINARIES}
    ax_y = {ax: np.array([s.axes[ax] if s.axes[ax] is not None else -100
                          for s in te]) for ax in AXES}

    P_phone: dict[str, dict] = {}
    P_test: dict[str, dict] = {}
    for tag, d, _, _ in MODELS:
        m, size, roi = load(d)
        print(f"跑 {tag}（size={size} roi={roi}）…", flush=True)
        ax_p, bin_p = probs_of(m, phone, size, roi)
        P_phone[tag] = {"axes": ax_p, "bins": bin_p}
        ax_t, bin_t = probs_of(m, te, size, roi)
        P_test[tag] = {"axes": ax_t, "bins": bin_t}
        del m
        torch.cuda.empty_cache()

    print("\n=== 手机批（舌形，训练未见）===")
    print(f"{'原子':8s}{'正类':>6s}" + "".join(f"{t:>10s}" for t, *_ in MODELS)
          + f"{'avg 224+384':>12s}{'oracle':>8s}")
    for a in BINARIES:
        y = gy[a]
        if len(set(y)) < 2:
            continue
        f1s = {}
        for tag, *_ in MODELS:
            p = np.array(P_phone[tag]["bins"][a]) >= 0.5
            f1s[tag] = f1_score(y, p, zero_division=0)
        avg = (np.array(P_phone["v5_224"]["bins"][a])
               + np.array(P_phone["v8_384"]["bins"][a])) / 2 >= 0.5
        f_avg = f1_score(y, avg, zero_division=0)
        best = max(f1s.values())
        print(f"{ATOM_NAME[a]:8s}{int(y.sum()):6d}"
              + "".join(f"{f1s[t]:10.3f}" for t, *_ in MODELS)
              + f"{f_avg:12.3f}{best:8.3f}")

    print("\n=== 域内测试集（四轴）===")
    print(f"{'轴':8s}" + "".join(f"{t:>10s}" for t, *_ in MODELS)
          + f"{'avg 224+384':>12s}{'oracle':>8s}")
    for ax in AXES:
        y = ax_y[ax]
        keep = y != -100
        if keep.sum() == 0:
            continue
        accs = {}
        for tag, *_ in MODELS:
            p = np.argmax(np.array(P_test[tag]["axes"][ax]), 1)
            accs[tag] = float((p[keep] == y[keep]).mean())
        pa = (np.array(P_test["v5_224"]["axes"][ax])
              + np.array(P_test["v8_384"]["axes"][ax])) / 2
        f_avg = float((pa.argmax(1)[keep] == y[keep]).mean())
        print(f"{ax:8s}" + "".join(f"{accs[t]:10.3f}" for t, *_ in MODELS)
              + f"{f_avg:12.3f}{max(accs.values()):8.3f}")

    np.savez(OUT / "dual_probs.npz",
             **{f"{t}_{k}": np.array(v) for t in P_phone
                for k, v in P_phone[t]["bins"].items()})
    print("\n概率已存 out/dual_probs.npz（可复核/另做阈值）")


if __name__ == "__main__":
    main()
