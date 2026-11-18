# -*- coding: utf-8 -*-
"""光照与色彩压力测试：色温、曝光、对比度、饱和度扰动下的四轴准确率。

为什么做：四轴里三个是颜色决策（舌色/苔色/厚薄），而整个实验体系里没有任何
一条关于色温、曝光、美颜滤镜的测试。评委办公室的暖光、手机的美颜，都可能
让苔色判错——这是最容易被现场击穿、也最没数的一块。

顺带测一个便宜的补救：灰度世界白平衡（grey-world）能否把掉下去的准确率拉回来。

    python src/stress_color.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from data import build_samples, make_transform
from model import TongueNet
from schema import AXES
from train import Cfg, split

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = Path(r"D:/workspace/src/tongue-train/out/v17_tdx/model.pt")


def warm(img: Image.Image, k: float = 1.15) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    a[..., 0] *= k
    a[..., 2] *= 1.0 / k
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def cool(img: Image.Image) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    a[..., 0] *= 0.87
    a[..., 2] *= 1.15
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def grey_world(img: Image.Image) -> Image.Image:
    """最朴素的白平衡：把三通道均值拉平。20 行的量级。"""
    a = np.asarray(img).astype(np.float32)
    m = a.reshape(-1, 3).mean(0) + 1e-6
    a *= (m.mean() / m)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def white_patch(img: Image.Image, q: float = 99.5) -> Image.Image:
    """白块法白平衡：把每个通道的高光分位拉到 255。

    比灰度世界更适合舌象——画面里有牙齿/高光可作为白参考，
    而"整体平均是灰"在这里不成立（大面积是肤色和舌头）。
    """
    a = np.asarray(img).astype(np.float32)
    hi = np.percentile(a.reshape(-1, 3), q, axis=0) + 1e-6
    a *= (255.0 / hi)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def low_contrast(img: Image.Image) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(0.75)


def high_sat(img: Image.Image) -> Image.Image:
    return ImageEnhance.Color(img).enhance(1.35)


def low_sat(img: Image.Image) -> Image.Image:
    return ImageEnhance.Color(img).enhance(0.6)


def bright(img: Image.Image) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(1.2)


def dark(img: Image.Image) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(0.8)


PERTURB = {
    "基线": lambda im: im,
    "暖光 +2000K": warm,
    "冷光 -2000K": cool,
    "低对比度": low_contrast,
    "高饱和": high_sat,
    "低饱和": low_sat,
    "过曝 +20%": bright,
    "欠曝 -20%": dark,
    "基线+白块校正": white_patch,
    "暖光+灰度世界": lambda im: grey_world(warm(im)),
    "暖光+白块校正": lambda im: white_patch(warm(im)),
    "冷光+白块校正": lambda im: white_patch(cool(im)),
    "低饱和+白平衡校正": lambda im: grey_world(low_sat(im)),
}


class Perturbed(Dataset):
    def __init__(self, rows, size: int, fn):
        self.rows = rows
        self.tf = make_transform(False, size)
        self.fn = fn

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        im = Image.open(self.rows[i].path).convert("RGB")
        return self.tf(self.fn(im))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT))
    args = ap.parse_args()
    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    _, _, te = split(build_samples(cfg), cfg)

    ck = torch.load(args.ckpt, map_location=DEV)
    net = TongueNet().to(DEV)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    size = int((ck.get("cfg") or {}).get("size", 224))
    print(f"模型 {CKPT.parent.name}，输入 {size}，测试集 {len(te)} 张\n")

    truth = {a: np.array([s.axes[a] if s.axes[a] is not None else -100
                          for s in te]) for a in AXES}

    print(f"{'扰动':18s}" + "".join(f"{a:>12s}" for a in AXES) + "   变化(苔色)")
    base = None
    for name, fn in PERTURB.items():
        dl = DataLoader(Perturbed(te, size, fn), batch_size=64, shuffle=False)
        pred = {a: [] for a in AXES}
        with torch.no_grad():
            for x in dl:
                o = net(x.to(DEV))
                for a in AXES:
                    pred[a] += o[f"axis:{a}"].argmax(1).cpu().tolist()
        accs = {}
        for a in AXES:
            keep = truth[a] != -100
            accs[a] = float((np.array(pred[a])[keep] == truth[a][keep]).mean())
        if base is None:
            base = accs
        line = f"{name:18s}" + "".join(f"{accs[a]:12.3f}" for a in AXES)
        if base and name != "基线":
            line += f"   {accs['coat_color'] - base['coat_color']:+.3f}"
        print(line)


if __name__ == "__main__":
    main()
