# -*- coding: utf-8 -*-
"""数据源 → 统一样本表（带逐轴 mask）。

三个来源的标注粒度完全不同，这里只做一件事：把每个来源**确定标了**的维度填上，
没标的留 None。训练时 None 的维度不进 loss。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from schema import AXES, BINARIES, TMC_MAP, TRAIN4_MAP


@dataclass
class Sample:
    path: str
    source: str
    axes: dict[str, int | None] = field(default_factory=dict)   # 轴 → 类别下标
    bins: dict[str, int | None] = field(default_factory=dict)   # 原子 → 0/1


# --------------------------------------------------------------------------
# 百度舌象集：目录即四轴，文件名括号补舌形
# --------------------------------------------------------------------------
def from_baidu(root: Path) -> list[Sample]:
    out: list[Sample] = []
    for p in sorted(root.rglob("*.jpg")):
        parts = p.parts
        if "拍摄不规范" in parts:
            continue
        d1, d2 = parts[-3], parts[-2]
        axes: dict[str, int | None] = {
            "color": None, "coat_color": None, "thickness": None, "greasy": None,
        }
        for c in ("淡红舌", "淡白舌", "红舌", "绛舌", "青紫舌"):
            if d1.startswith(c):
                axes["color"] = ["淡红舌", "淡白舌", "红舌", "绛舌", "青紫舌"].index(c)
                break
        for c in ("灰黑苔", "白苔", "黄苔"):
            if c in d1:
                axes["coat_color"] = ["白苔", "黄苔", "灰黑苔"].index(c)
                break
        if "厚苔" in d2:
            axes["thickness"] = 1
        elif "薄苔" in d2:
            axes["thickness"] = 0
        if "非腻苔" in d2:
            axes["greasy"] = 1          # 非腻
        elif "腻苔" in d2:
            axes["greasy"] = 0          # 腻
        bins = {a: None for a in BINARIES}
        m = re.search(r"[（(]([^）)]*)[）)]", p.stem)
        if m:
            note = m.group(1)
            for key, atom in (("齿痕", "L1-T007"), ("剥苔", "L1-T019"),
                              ("裂纹", "L1-T008"), ("点刺", "L1-T012")):
                if key in note:
                    bins[atom] = 1
        out.append(Sample(str(p), "baidu", axes, bins))
    return out


# --------------------------------------------------------------------------
# train4：15 标签，只用于「舌形」二分类；四轴不完整，一律留 None
# --------------------------------------------------------------------------
def from_train4(project: Path, shape_only: bool = True) -> list[Sample]:
    ann = project / "emb" / "train4.jsonl"
    if not ann.exists():
        return []
    # train4 只标过这四项舌形；剥苔/胖大/苔滑/点刺**从未标注**，
    # 若当成负样本会直接教反（v1 就踩了：剥苔 F1 只有 0.49）。
    T4_BINARIES = {"L1-T007", "L1-T008", "L1-T009", "L1-T010"}
    out: list[Sample] = []
    for line in ann.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        img = project / obj["image_path"]
        if not img.exists():
            continue
        atoms = {a for lab in obj["labels"] for a in TRAIN4_MAP.get(lab, [])}
        bins = {a: (1 if a in atoms else 0) if a in T4_BINARIES else None
                for a in BINARIES}
        axes: dict[str, int | None] = {
            "color": None, "coat_color": None, "thickness": None, "greasy": None,
        }
        if not shape_only:
            # 保守：只有「舌淡白」可以确定性映射到舌淡，其余颜色标签不完整
            if "L1-T002" in atoms:
                axes["color"] = 1
        out.append(Sample(str(img), "train4", axes, bins))
    return out


# --------------------------------------------------------------------------
# TMC-Tongue：COCO 检测标注 → 图像级标签
# --------------------------------------------------------------------------
TMC_KEY = {
    "healthy tongue": "healthy", "healthy": "healthy",
    "peeling coating": "peeling", "peeling": "peeling",
    "red tongue": "red", "red": "red",
    "purple tongue": "purple", "purple": "purple",
    "chubby tongue": "chubby", "chubby": "chubby",
    "thin tongue": "thin", "thin": "thin",
    "red dot tongue": "reddot", "red dot": "reddot", "reddot": "reddot",
    "cracked tongue": "cracked", "cracked": "cracked",
    "dentate tongue": "dentate", "dentate": "dentate",
    "white coating tongue": "white", "white": "white",
    "yellow coating tongue": "yellow", "yellow": "yellow",
    "black coating tongue": "black", "black": "black",
    "smooth coating tongue": "smooth", "smooth": "smooth",
}


def _tmc_key(name: str) -> str | None:
    low = re.sub(r"[_\-]", " ", name.strip().lower())
    if low in TMC_KEY:
        return TMC_KEY[low]
    for k, v in TMC_KEY.items():
        if k in low:
            return v
    return None


def from_tmc(root: Path) -> list[Sample]:
    """期望结构：root/**/annotations (COCO json) + 同名 images/ 目录。

    TMC 提供 coco/txt/xml 三种，这里只读 COCO。
    """
    if not root.exists():
        return []
    out: list[Sample] = []
    for coco_path in root.rglob("*.json"):
        if "coco" not in str(coco_path).lower() and "instance" not in coco_path.name.lower():
            continue
        try:
            coco = json.loads(coco_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "images" not in coco or "annotations" not in coco:
            continue
        cats = {c["id"]: _tmc_key(c.get("name", "")) for c in coco.get("categories", [])}
        per_img: dict[int, set[str]] = {}
        for a in coco["annotations"]:
            k = cats.get(a.get("category_id"))
            if k:
                per_img.setdefault(a["image_id"], set()).add(k)
        for im in coco["images"]:
            keys = per_img.get(im["id"], set())
            if not keys:
                continue
            f = im.get("file_name") or im.get("path")
            if not f:
                continue
            img = (coco_path.parent / f)
            if not img.exists():
                cand = list(root.rglob(Path(f).name))
                if not cand:
                    continue
                img = cand[0]
            axes: dict[str, int | None] = {
                "color": None, "coat_color": None, "thickness": None, "greasy": None,
            }
            if "red" in keys:
                axes["color"] = 2
            elif "purple" in keys:
                axes["color"] = 4
            elif "healthy" in keys:
                axes["color"] = 0
            if "white" in keys:
                axes["coat_color"] = 0
            elif "yellow" in keys:
                axes["coat_color"] = 1
            elif "black" in keys:
                axes["coat_color"] = 2
            bins = {a: 0 for a in BINARIES}
            for k in keys:
                atom = TMC_MAP.get(k)
                if atom in bins:
                    bins[atom] = 1
            out.append(Sample(str(img), "tmc", axes, bins))
    return out


def build_samples(cfg) -> list[Sample]:
    samples: list[Sample] = []
    if "baidu" in cfg.sources:
        samples += from_baidu(Path(cfg.baidu_root))
    if "train4" in cfg.sources:
        samples += from_train4(Path(cfg.train4_root), shape_only=cfg.train4_shape_only)
    if "tmc" in cfg.sources:
        samples += from_tmc(Path(cfg.tmc_root))
    # 去重（同一张图可能被多个来源收录）
    seen: set[str] = set()
    uniq: list[Sample] = []
    for s in samples:
        key = str(Path(s.path).resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s)
    return uniq


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def make_transform(train: bool, size: int = 224):
    from torchvision import transforms
    if not train:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    # 舌色/苔色靠颜色判断，**不做色相抖动**，只用极轻微亮度对比度
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class TongueDataset(Dataset):
    """preload=True 时把所有图一次性解码成 uint8 常驻内存。

    Windows 上 DataLoader 每轮都要重新 spawn 子进程，磁盘 + 进程开销
    把吞吐压到 37 图/秒（约为 GPU 上限的 1/5）。1,901 张常驻只需 0.4 GB，
    合并 train4 后约 1.5 GB，16.9 GB 的机器放得下。
    """

    def __init__(self, samples: list[Sample], train: bool, size: int = 224,
                 preload: bool = False, cache_side: int = 256):
        self.samples = samples
        self.tf = make_transform(train, size)
        self.arrays = None
        if preload:
            import numpy as np
            from tqdm import tqdm
            arr = np.zeros((len(samples), cache_side, cache_side, 3), dtype=np.uint8)
            for i, s in enumerate(tqdm(samples, desc="预载入内存", leave=False)):
                try:
                    im = Image.open(s.path).convert("RGB").resize(
                        (cache_side, cache_side), Image.BILINEAR)
                    arr[i] = np.asarray(im)
                except Exception:
                    pass
            self.arrays = arr

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        if self.arrays is not None:
            img = Image.fromarray(self.arrays[i])
        else:
            try:
                img = Image.open(s.path).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224))
        x = self.tf(img)
        targets = {}
        for ax, atoms in AXES.items():
            v = s.axes.get(ax)
            targets[ax] = torch.tensor(-100 if v is None else v, dtype=torch.long)
        for a in BINARIES:
            v = s.bins.get(a)
            targets[a] = torch.tensor(-1.0 if v is None else float(v))
        return x, targets


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    keys = batch[0][1].keys()
    tg = {k: torch.stack([b[1][k] for b in batch]) for k in keys}
    return xs, tg
