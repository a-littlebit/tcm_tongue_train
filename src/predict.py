# -*- coding: utf-8 -*-
"""单图推理：输出主仓 `--tongue` 能直接吃的原子列表。

    python src/predict.py --image a.jpg --ckpt out/baidu_v1/model.pt
    python src/predict.py --image a.jpg --json     # 给 normalize.from_modalities

输出两段：
  atoms   每个轴取 argmax（或二分类过阈值），得到 atom_id + confidence
  probs   全量概率，便于排查「模型犹豫在哪」

阈值默认 0.5，可按轴覆盖：--thr color=0.6,thickness=0.55
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import make_transform                       # noqa: E402
from model import TongueNet                           # noqa: E402
from schema import ATOM_NAME, AXES, BINARIES          # noqa: E402


def parse_thr(s: str | None) -> dict[str, float]:
    thr = {ax: 0.5 for ax in AXES}
    thr.update({a: 0.5 for a in BINARIES})
    if s:
        for part in s.split(","):
            if "=" in part:
                k, v = part.split("=")
                thr[k.strip()] = float(v)
    return thr


@torch.no_grad()
def infer(image_path: str, ckpt: str, size: int, thr: dict[str, float],
          device: str | None = None, with_shape: bool = False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location=device)
    model = TongueNet().to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # 只输出实测可用的原子：caps.json 里 cap=0 的一律不吐。
    # 没有训练过的二分类头（剥苔/点刺/胖大/苔滑）权重是随机初始化，
    # 会给 0.99 这种假高置信——不拦掉比不输出更糟。
    caps_path = Path(ckpt).parent / "caps.json"
    caps = json.loads(caps_path.read_text(encoding="utf-8")) if caps_path.exists() else {}

    # 训练时用了 ROI 的话，推理必须一致，否则分布对不上
    roi = (ck.get("cfg") or {}).get("roi", "none")
    img = Image.open(image_path).convert("RGB")
    if roi and roi != "none":
        from roi import tongue_roi
        img = tongue_roi(img, roi, out_size=size * 2)
    x = make_transform(False, size)(img)[None].to(device)
    out = model(x)

    atoms, probs = [], {}
    for ax, atom_ids in AXES.items():
        p = torch.softmax(out[f"axis:{ax}"][0], 0).cpu()
        probs[ax] = {ATOM_NAME[a]: round(float(p[i]), 4) for i, a in enumerate(atom_ids)}
        idx = int(p.argmax())
        atom = atom_ids[idx]
        conf = float(p[idx])
        if ax == "greasy":
            # 轴是「腻 / 非腻」，只有腻才产出原子
            if idx == 0 and conf >= thr[ax] and caps.get(atom, 1.0) > 0:
                atoms.append({"atom_id": atom, "name": ATOM_NAME[atom],
                              "confidence": round(conf, 4)})
            continue
        if conf >= thr.get(ax, 0.5) and caps.get(atom, 1.0) > 0:
            atoms.append({"atom_id": atom, "name": ATOM_NAME[atom],
                          "confidence": round(conf, 4)})

    for a in BINARIES:
        p = float(torch.sigmoid(out[f"bin:{a}"][0]))
        usable = caps.get(a, 0.0) > 0
        probs[ATOM_NAME[a]] = round(p, 4) if usable else None
        if not with_shape:
            continue        # 舌形跨源不稳（裂纹 0.917→0.685），默认不进管道
        if usable and p >= thr.get(a, 0.5):
            atoms.append({"atom_id": a, "name": ATOM_NAME[a],
                          "confidence": round(p, 4)})
    return atoms, probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", default=str(Path(__file__).resolve().parents[1]
                                          / "out" / "baidu_v1" / "model.pt"))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--thr", default=None, help="按轴覆盖阈值，如 color=0.6")
    ap.add_argument("--with-shape", action="store_true",
                    help="同时输出舌形原子（齿痕/裂纹等）。默认关闭："
                         "舌形跨源不稳，先只上四轴")
    ap.add_argument("--json", action="store_true",
                    help="输出主仓多模态接口格式（含 source=tongue）")
    args = ap.parse_args()

    atoms, probs = infer(args.image, args.ckpt, args.size, parse_thr(args.thr),
                         with_shape=args.with_shape)
    if args.json:
        print(json.dumps([{**a, "source": "tongue"} for a in atoms],
                         ensure_ascii=False))
        return
    print("识别结果：")
    for a in atoms:
        print(f"  {a['atom_id']} {a['name']:8s} {a['confidence']:.3f}")
    print("\n各轴概率：")
    for k, v in probs.items():
        if isinstance(v, dict):
            print(f"  {k}: " + "  ".join(f"{n} {p:.3f}" for n, p in v.items()))
        elif v is None:
            print(f"  {k}: （未训练，不输出）")
        else:
            print(f"  {k}: {v:.3f}")


if __name__ == "__main__":
    main()
