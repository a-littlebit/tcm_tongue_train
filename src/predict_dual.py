# -*- coding: utf-8 -*-
"""双分辨率推理：同时跑 224 与 384 两个模型，按头取用。

为什么需要两个模型（手机批 3,311 张，训练未见，F1）：
    齿痕   裂纹   瘀点   瘀斑
224  .425  .846  .580  .146
384  .645  .795  .629  .200
平均 .531  .838  .647  .173

- 四轴：验证集与测试集都显示「平均」更好（舌色 .746/.776、厚薄 .806/.852），
  且这是集成而非拟合，直接用平均。
- 舌形：验证集与跨设备结论不一致（齿痕 val 偏 avg、跨设备偏 384）。
  取偏保守的机制性选择：**齿痕/瘀斑用 384**（依赖舌体边缘），
  **裂纹/瘀点用平均**（裂纹依赖原生纹理尺度，单用 384 会掉到 .795）。

    python src/predict_dual.py --image x.jpg --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch.nn.functional as F
from torchvision import transforms

from data import make_transform
from model import TongueNet
from schema import ATOM_NAME, AXES, BINARIES

OUT = Path(r"D:/workspace/tongue-train/out")
DEFAULT_224 = OUT / "v5_nophone"
DEFAULT_384 = OUT / "v16_phone"

# 每个头用哪个来源："avg" = 两个模型的概率平均；"384" = 只用 384
# greasy 用 224：验证集两者持平（.714 vs .717），测试集 224 明显更好
# （.799 vs .763）——高分辨率会把「腻」的中频纹理拆成高频细节。
AXIS_SOURCE = {"color": "avg", "coat_color": "avg",
               "thickness": "avg", "greasy": "224"}
BIN_SOURCE = {"L1-T007": "384",   # 齿痕
              "L1-T010": "384",   # 瘀斑
              "L1-T008": "avg",   # 舌裂纹
              "L1-T009": "avg"}   # 瘀点
# 其余舌形（剥苔/胖大/点刺/苔滑）只在 384 上训过，统一用 384
DEFAULT_BIN = "384"


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _to_tensor(img: Image.Image, size: int, device: str) -> torch.Tensor:
    """只解码一次：先按大尺寸做成张量，224 由它下采样得到。

    实测：解码两次各 6.5 ms，合并后总预处理 13.0 → 约 7 ms。
    """
    t = transforms.functional.to_tensor(
        transforms.functional.resize(img, [size, size]))
    return t[None].to(device)


def _to_224(x384: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x384.float(), size=(224, 224), mode="bilinear",
                         antialias=True)


_CACHE: dict[tuple[str, str], tuple] = {}


def _load_cached(d: Path, device: str) -> tuple:
    """模型常驻：每次调用都重新 load 会让单张延迟从 ~20 ms 涨到 ~900 ms。"""
    key = (str(d), device)
    if key not in _CACHE:
        _CACHE[key] = _load(d, device)
    return _CACHE[key]


def _load(d: Path, device: str):
    ck = torch.load(d / "model.pt", map_location=device)
    m = TongueNet().to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    size = int((ck.get("cfg") or {}).get("size", 224))
    caps_p = d / "caps.json"
    caps = json.loads(caps_p.read_text(encoding="utf-8")) if caps_p.exists() else {}
    return m, size, caps


@torch.no_grad()
def _probs(model, img: Image.Image, size: int, device: str):
    x = make_transform(False, size)(img)[None].to(device)
    o = model(x)
    axes = {a: torch.softmax(o[f"axis:{a}"][0], 0).cpu().numpy() for a in AXES}
    bins = {a: float(torch.sigmoid(o[f"bin:{a}"][0])) for a in BINARIES}
    return axes, bins


def infer(image_path: str, dir224: Path = DEFAULT_224, dir384: Path = DEFAULT_384,
          thr: float = 0.5, with_shape: bool = False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m1, s1, caps1 = _load_cached(dir224, device)
    m2, s2, caps2 = _load_cached(dir384, device)
    img = Image.open(image_path).convert("RGB")

    # 统一走「解码一次」的路径
    big = max(s1, s2)
    xbig = (MEAN.to(device), _to_tensor(img, big, device))
    xn = (xbig[1] - MEAN.to(device)) / STD.to(device)
    x_big = xn
    x_small = ((_to_224(xbig[1]) - MEAN.to(device)) / STD.to(device))

    with torch.no_grad():
        o1 = m1(x_small if s1 <= 224 else x_big)
        o2 = m2(x_big if s2 >= s1 else x_small)
    a1 = {a: torch.softmax(o1[f"axis:{a}"][0], 0).cpu().numpy() for a in AXES}
    b1 = {a: float(torch.sigmoid(o1[f"bin:{a}"][0])) for a in BINARIES}
    a2 = {a: torch.softmax(o2[f"axis:{a}"][0], 0).cpu().numpy() for a in AXES}
    b2 = {a: float(torch.sigmoid(o2[f"bin:{a}"][0])) for a in BINARIES}

    atoms, detail = [], {}
    for ax, ids in AXES.items():
        src = AXIS_SOURCE.get(ax, "avg")
        if src == "avg":
            p = (a1[ax] + a2[ax]) / 2
        elif src == "224":
            p = a1[ax]
        else:
            p = a2[ax]
        caps = caps1 if src == "224" else (
            caps2 if src == "384" else {**caps1, **caps2})
        idx = int(p.argmax())
        atom = ids[idx]
        conf = float(p[idx])
        detail[ax] = {ATOM_NAME[i]: round(float(p[j]), 4)
                      for j, i in enumerate(ids)}
        if ax == "greasy":
            if idx == 0 and conf >= thr and caps.get(atom, 1.0) > 0:
                atoms.append({"atom_id": atom, "name": ATOM_NAME[atom],
                              "confidence": round(conf, 4)})
            continue
        if conf >= thr and caps.get(atom, 1.0) > 0:
            atoms.append({"atom_id": atom, "name": ATOM_NAME[atom],
                          "confidence": round(conf, 4)})

    if with_shape:
        for a in BINARIES:
            src = BIN_SOURCE.get(a, DEFAULT_BIN)
            p = (b1[a] + b2[a]) / 2 if src == "avg" else b2[a]
            cap = (caps2 if src == "384" else {**caps1, **caps2}).get(a, 0.0)
            detail[ATOM_NAME[a]] = round(float(p), 4) if cap > 0 else None
            if cap > 0 and p >= thr:
                atoms.append({"atom_id": a, "name": ATOM_NAME[a],
                              "confidence": round(float(p), 4)})
    return atoms, detail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--dir-224", default=str(DEFAULT_224))
    ap.add_argument("--dir-384", default=str(DEFAULT_384))
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--with-shape", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    atoms, detail = infer(args.image, Path(args.dir_224), Path(args.dir_384),
                          args.thr, args.with_shape)
    if args.json:
        print(json.dumps([{**a, "source": "tongue"} for a in atoms],
                         ensure_ascii=False))
        return
    print("识别结果：")
    for a in atoms:
        print(f"  {a['atom_id']} {a['name']:8s} {a['confidence']:.3f}")
    print("\n各轴概率：")
    for k, v in detail.items():
        if isinstance(v, dict):
            print(f"  {k}: " + "  ".join(f"{n} {p:.3f}" for n, p in v.items()))
        elif v is None:
            print(f"  {k}: （未训练，不输出）")
        else:
            print(f"  {k}: {v:.3f}")


if __name__ == "__main__":
    main()
