# -*- coding: utf-8 -*-
"""跨源检查：在百度集上量舌形头的「判有比例」，用来发现先验漂移。

    python src/cross_check.py --ckpt out/v4/model.pt

v2 的教训：同源 F1 0.92 的裂纹头，在百度集上判「有」48%（自然 3–10%），
因为 train4 阳性富集（裂纹 55%）。加入 TMC（裂纹 25%、齿痕 16%）后
这个比例应该明显下降。**这里测的是分布，不是准确率**——百度集只标了部分
正例，没标的不等于没有，所以只能看比例和单侧召回。
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import make_transform        # noqa: E402
from model import TongueNet            # noqa: E402
from schema import ATOM_NAME, BINARIES  # noqa: E402

BAIDU = Path(r"D:/workspace/src/tcm/.cache/tongue_probe/full")
REF = {"L1-T007": "15–25%", "L1-T008": "3–10%", "L1-T009": "<10%",
       "L1-T010": "<10%", "L1-T011": "5–15%", "L1-T012": "<10%",
       "L1-T019": "<10%", "L1-T020": "<10%"}


@torch.no_grad()
def positives(model, files, size: int, bs: int = 64) -> dict[str, int]:
    tf = make_transform(False, size)
    cnt = {a: 0 for a in BINARIES}
    for i in range(0, len(files), bs):
        ims = [tf(Image.open(p).convert("RGB")) for p in files[i:i + bs]]
        out = model(torch.stack(ims).to("cuda" if torch.cuda.is_available() else "cpu"))
        for a in BINARIES:
            cnt[a] += int((torch.sigmoid(out[f"bin:{a}"]) >= 0.5).sum())
    return cnt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cuda" if torch.cuda.is_available() else "cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TongueNet().to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    files = [p for p in BAIDU.rglob("*.jpg") if "拍摄不规范" not in str(p)]
    random.Random(0).shuffle(files)
    sample = files[:args.n]
    cnt = positives(model, sample, args.size)

    print(f"百度集随机 {len(sample)} 张（样本外来源），舌形头判「有」的比例：")
    print(f"  {'原子':8s} {'判有':>8s}  {'自然人群参考':12s}")
    for a in BINARIES:
        if cnt[a] == 0 and a not in ("L1-T010",):
            continue
        print(f"  {ATOM_NAME[a]:8s} {cnt[a] / len(sample):8.1%}  {REF.get(a, '—'):12s}")

    # 单侧召回：百度集文件名里标了「齿痕」的图，模型该判出来
    pos = [p for p in files if "齿痕" in p.stem]
    if pos:
        c = positives(model, pos, args.size)["L1-T007"]
        print(f"\n齿痕单侧召回（{len(pos)} 张文件名标注正例）：{c / len(pos):.1%}")


if __name__ == "__main__":
    main()
