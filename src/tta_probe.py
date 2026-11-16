# -*- coding: utf-8 -*-
"""多尺度推理：full + center + texture 三个视图的概率取平均。

动机：ROI 对齿痕有利（召回 .28→.47）但对裂纹有害（.81→.44）。
如果两者在不同视图下互补，平均后可能两头都不丢，且不需要重训。
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import TongueDataset, from_train4
from model import TongueNet
from schema import ATOM_NAME, BINARIES

T4 = Path(r"D:/workspace/src/tcm/model/tongue")
VIEWS = {"full": "none", "center": "center", "texture": "texture"}


def main() -> None:
    phone = from_train4(T4, phone=True)
    gts = {a: [s.bins[a] for s in phone] for a in BINARIES}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load("../out/v5_nophone/model.pt", map_location=dev)
    model = TongueNet().to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    probs: dict[str, dict[str, list]] = {}
    with torch.no_grad():
        for name, roi in VIEWS.items():
            ds = TongueDataset(phone, False, 224, preload=True, roi=roi)
            dl = DataLoader(ds, batch_size=64, shuffle=False)
            got = {a: [] for a in BINARIES}
            for x, _ in dl:
                o = model(x.to(dev))
                for a in BINARIES:
                    got[a] += torch.sigmoid(o[f"bin:{a}"]).cpu().tolist()
            probs[name] = got
            print(f"  视图 {name} 完成")

    print(f"\n{'原子':8s} {'正类':>6s} {'视图':>8s} {'P':>6s} {'R':>6s} {'F1':>6s}")
    for a in BINARIES:
        y = np.array([v for v in gts[a] if v is not None])
        if len(set(y)) < 2:
            continue
        for tag, p in (("full", np.array(probs["full"][a])),
                       ("均值", np.mean([np.array(probs[k][a]) for k in VIEWS], 0))):
            b = (p >= 0.5).astype(int)
            print(f"{ATOM_NAME[a]:8s} {int(y.sum()):6d} {tag:>8s} "
                  f"{precision_score(y, b, zero_division=0):6.3f} "
                  f"{recall_score(y, b, zero_division=0):6.3f} "
                  f"{f1_score(y, b, zero_division=0):6.3f}")


if __name__ == "__main__":
    main()
