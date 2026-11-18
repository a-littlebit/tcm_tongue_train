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

from schema import AXES, BINARIES, TRAIN4_MAP


@dataclass
class Sample:
    path: str
    source: str
    axes: dict[str, int | None] = field(default_factory=dict)   # 轴 → 类别下标
    bins: dict[str, int | None] = field(default_factory=dict)   # 原子 → 0/1
    # 辅助标签：1=淡白，0=非淡白，None=未标。
    # 四分类会丢掉"Pale=0 但分不清淡红/红"的那 3,281 张，二分类能利用它们。
    pale: int | None = None


# --------------------------------------------------------------------------
# 百度舌象集：目录即四轴，文件名括号补舌形
# --------------------------------------------------------------------------
def from_baidu(root: Path, absence_negative: tuple[str, ...] = ()) -> list[Sample]:
    """`absence_negative`：把这些原子的「未标注」当成阴性。

    百度集的舌形只在文件名括号里标阳性，未标注的图既有"确实没有"也有
    "注释者没标"。齿痕 29.4%、剥苔 8.4% 的阳性率像完整标注，可以这么补；
    裂纹只有 1.0%（TMC 是 25%），明显是稀疏标注，**不能**当阴性。
    """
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
        note = m.group(1) if m else ""
        for key, atom in (("齿痕", "L1-T007"), ("剥苔", "L1-T019"),
                          ("裂纹", "L1-T008"), ("点刺", "L1-T012")):
            if key in note:
                bins[atom] = 1
            elif atom in absence_negative:
                bins[atom] = 0
        out.append(Sample(str(p), "baidu", axes, bins,
                          pale=None if axes.get("color") is None
                          else int(axes["color"] == 1)))
    return out


# --------------------------------------------------------------------------
# train4：15 标签，只用于「舌形」二分类；四轴不完整，一律留 None
# --------------------------------------------------------------------------
PHONE_MAKE = {"xiaomi", "huawei", "oppo", "vivo", "apple", "samsung",
              "honor", "meizu", "oneplus", "realme", "redmi"}


def _is_phone_capture(path: Path) -> bool:
    """判断是不是手机拍的：厂商 EXIF，或竖构图+长边≥1200。

    train4 里有 3,311 张 1800x4000（Xiaomi EXIF）的手机竖拍，
    标签极度阳性富集（苔厚 97.5%、裂纹 83.5%），单独成批。
    """
    try:
        im = Image.open(path)
        w, h = im.size
        make = str(im.getexif().get(271) or "").strip().lower()
    except Exception:
        return False
    if make in PHONE_MAKE:
        return True
    return max(w, h) / max(1, min(w, h)) > 1.6 and max(w, h) >= 1200


def from_train4(project: Path, shape_only: bool = True,
                phone: bool | None = None) -> list[Sample]:
    """phone=True 只取手机拍摄，False 只取非手机，None 全要。"""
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
        is_phone = _is_phone_capture(img)
        if phone is not None and is_phone != phone:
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
        out.append(Sample(str(img), "train4phone" if is_phone else "train4",
                          axes, bins))
    return out


# --------------------------------------------------------------------------
# TMC-Tongue：COCO 检测标注 → 图像级标签
# --------------------------------------------------------------------------
# TMC 类目是拼音。注意「剥苔 / 光滑苔」是**苔质**不是苔色——它们与白苔
# 同时出现 280 / 173 次，塞进苔色轴会把标签教乱，所以只进二分类头。
TMC_AXIS = {
    "jiankangshe": ("color", 0),      # 健康舌 ≈ 舌淡红（仅 19 张）
    "hongshe": ("color", 2),
    "zishe": ("color", 4),
    "baitaishe": ("coat_color", 0),
    "huangtaishe": ("coat_color", 1),
    "heitaishe": ("coat_color", 2),
}
TMC_BIN = {
    "chihenshe": "L1-T007",     # 齿痕舌
    "liewenshe": "L1-T008",     # 裂纹舌
    "hongdianshe": "L1-T012",   # 红点舌 → 点刺
    "pangdashe": "L1-T011",     # 胖大舌
    "botaishe": "L1-T019",      # 剥落苔
    "huataishe": "L1-T020",     # 光滑苔 → 苔滑
}
TMC_IGNORE = {"shoushe", "shenquao", "shenqutu", "gandanao", "gandantu",
              "piweiao", "piweitu", "xinfeiao", "xinfeitu"}


def from_tmc(root: Path) -> list[Sample]:
    """COCO 检测标注 → 图像级标签。

    结构：<root>/**/<split>/annotations/*.json 与 <split>/images/*.jpg
    TMC 不标厚薄与腻否，这两轴一律 None；舌色或苔色内部冲突的图跳过
    （舌色 6 张、苔色约 89 张），不值得为此引入噪声。
    """
    if not root.exists():
        return []
    out: list[Sample] = []
    name_index: dict[str, Path] | None = None

    for coco_path in sorted(root.rglob("*.json")):
        try:
            coco = json.loads(coco_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "images" not in coco or "annotations" not in coco:
            continue
        cats = {c["id"]: str(c.get("name", "")).strip().lower()
                for c in coco.get("categories", [])}
        per_img: dict[int, set[str]] = {}
        for a in coco["annotations"]:
            key = cats.get(a.get("category_id"), "")
            if key:
                per_img.setdefault(a["image_id"], set()).add(key)

        img_dir = coco_path.parent.parent / "images"
        for im in coco["images"]:
            keys = per_img.get(im["id"], set()) - TMC_IGNORE
            if not keys:
                continue
            fname = im.get("file_name") or ""
            img = img_dir / fname
            if not img.exists():
                if name_index is None:
                    name_index = {p.name: p for p in root.rglob("*.jpg")}
                img = name_index.get(Path(fname).name)
                if img is None:
                    continue

            axes: dict[str, int | None] = {
                "color": None, "coat_color": None,
                "thickness": None, "greasy": None,
            }
            colors = {v for k, (ax, v) in TMC_AXIS.items()
                      if ax == "color" and k in keys}
            coats = {v for k, (ax, v) in TMC_AXIS.items()
                     if ax == "coat_color" and k in keys}
            if len(colors) == 1:
                axes["color"] = colors.pop()
            if len(coats) == 1:
                axes["coat_color"] = coats.pop()

            bins = {a: 0 for a in BINARIES}
            for k in keys:
                atom = TMC_BIN.get(k)
                if atom:
                    bins[atom] = 1
            # 瘀点/瘀斑 TMC 无对应类目，不能当负样本
            bins["L1-T009"] = None
            bins["L1-T010"] = None
            out.append(Sample(str(img), "tmc", axes, bins,
                              pale=None if axes.get("color") is None else 0))
    return out


# --------------------------------------------------------------------------
# TongueDx：智能手机/笔电自然场景拍摄，8 个二值属性
#   Chen et al., "Dr. Tongue", AAAI 2025. CC-BY-NC-SA 4.0（仅学术，需引用）
# --------------------------------------------------------------------------
TONGUEDX_ROOT = Path(r"D:/workspace/src/tongue-train/data/tonguedx/TongueDx2/release")
# 属性 → 我们的原子。注意两处近似，已在文档里标注：
#   Spot 记为「点刺」（数据集区分 Spot 与 Ecchymosis，前者指红点）
#   FurYellow=0 记为「苔白」（灰黑极少，不可避免带一点噪声）
TDX_BIN = {"Toothmark": "L1-T007", "Crack": "L1-T008",
           "Ecchymosis": "L1-T010", "Spot": "L1-T012"}


def from_tonguedx(root: Path = TONGUEDX_ROOT, only_ids: set[str] | None = None,
                  exclude_ids: set[str] | None = None,
                  seg: bool = False) -> list[Sample]:
    """读取 TongueDx。id 即受试者，官方 test.csv 是受试者级划分。"""
    import csv

    list_dir = root / "list"
    if not list_dir.exists():
        return []
    rows: dict[str, dict] = {}
    for f in sorted(list_dir.glob("*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            rows.setdefault(r["id"], r)

    out: list[Sample] = []
    for rid, r in rows.items():
        if only_ids is not None and rid not in only_ids:
            continue
        if exclude_ids and rid in exclude_ids:
            continue
        img = root / ("seg" if seg else "origin") / r["image_path"]
        if not img.exists():
            continue
        axes: dict[str, int | None] = {
            "color": 1 if r["TonguePale"] == "1" else None,   # 只取阳性，0 分不清淡红/红
            "coat_color": 1 if r["FurYellow"] == "1" else 0,
            "thickness": 1 if r["FurThick"] == "1" else 0,
            "greasy": None,                                   # 无腻标注
        }
        bins = {a: None for a in BINARIES}
        for attr, atom in TDX_BIN.items():
            bins[atom] = 1 if r[attr] == "1" else 0
        out.append(Sample(str(img), "tonguedx_seg" if seg else "tonguedx",
                          axes, bins,
                          pale=1 if r["TonguePale"] == "1" else 0))
    return out


def tonguedx_test_ids(root: Path = TONGUEDX_ROOT) -> set[str]:
    """官方 test.csv 的受试者 id。"""
    import csv

    p = root / "list" / "test.csv"
    if not p.exists():
        return set()
    return {r["id"] for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


def build_samples(cfg) -> list[Sample]:
    samples: list[Sample] = []
    if "baidu" in cfg.sources:
        samples += from_baidu(Path(cfg.baidu_root),
                              getattr(cfg, "baidu_absence_negative", ()))
    if "train4" in cfg.sources:
        # 只取非手机批，把手机批留给跨设备测试
        samples += from_train4(Path(cfg.train4_root),
                               shape_only=cfg.train4_shape_only, phone=False)
    if "tonguedx_seg" in cfg.sources:
        # 完美 ROI 上界实验：训练与测试都用抠好的舌头
        samples += from_tonguedx(seg=True, exclude_ids=tonguedx_test_ids())
    if "tonguedx" in cfg.sources:
        # 训练侧排除官方 test 受试者，保证测试干净
        samples += from_tonguedx(exclude_ids=tonguedx_test_ids())
    if "train4phone" in cfg.sources:
        # 手机批按受试者对半切：一半进训练，另一半留给跨设备测试
        split_file = getattr(cfg, "phone_split", "") or ""
        ph = from_train4(Path(cfg.train4_root),
                         shape_only=cfg.train4_shape_only, phone=True)
        if split_file and Path(split_file).exists():
            subj = set(json.loads(Path(split_file).read_text(encoding="utf-8"))
                       ["train_subjects"])
            before = len(ph)
            ph = [s for s in ph if Path(s.path).stem.split("_")[0] in subj]
            print(f"  手机批取训练半区 {len(ph)}/{before}")
        samples += ph
    if "tmc" in cfg.sources:
        samples += from_tmc(Path(cfg.tmc_root))
    # 若有高分辨率落盘缓存，把路径换成缓存（内存省一个数量级）
    cache_index = getattr(cfg, "cache_index", "") or ""
    if cache_index and Path(cache_index).exists():
        idx = json.loads(Path(cache_index).read_text(encoding="utf-8"))
        hit = 0
        for s in samples:
            c = idx.get(str(Path(s.path).resolve()).lower())
            if c and Path(c).exists():
                s.path = c
                hit += 1
        print(f"  缓存命中 {hit}/{len(samples)} → {cache_index}")

    # 去重（同一张图可能被多个来源收录）
    seen: set[str] = set()
    uniq: list[Sample] = []
    for s in samples:
        key = str(Path(s.path).resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s)

    # 注意：过采样**不能**放在这里。build_samples 的产物随后会被 split() 划分，
    # 复制出来的副本会被分到不同 splits，同一张图同时进训练和测试（数据泄漏）。
    # 正确做法见 train.py：划分完成后只复制训练集里的百度样本。
    return uniq


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class ColorJitterTemperature:
    """色温抖动：按通道增益模拟偏暖/偏冷的光源。

    torchvision 的 ColorJitter 没有色温项，但现场最常见的正是这个
    （办公室暖光、诊室白光、手机美颜）。增益按 k 一起作用到 R/B。
    """

    def __init__(self, k: float = 0.12, p: float = 0.5) -> None:
        self.k, self.p = k, p

    def __call__(self, im):
        import random

        import numpy as np

        if random.random() > self.p:
            return im
        k = 1.0 + random.uniform(-self.k, self.k)
        a = np.asarray(im).astype(np.float32)
        a[..., 0] *= k
        a[..., 2] *= 1.0 / k
        from PIL import Image as _I
        return _I.fromarray(np.clip(a, 0, 255).astype(np.uint8))


class WhitePatch:
    """白块法白平衡：把每通道高光分位拉到 255。

    训练时随机施加，让模型同时见过"原图"和"已校正图"，
    这样推理时无论用不用它都不会崩。实测：无条件对干净图施加
    会让舌色掉 5.1 个点，但在暖光下能把苔色从 −7.1 救到 −1.5。
    """

    def __init__(self, q: float = 99.5, p: float = 0.5) -> None:
        self.q, self.p = q, p

    def __call__(self, im):
        import random

        import numpy as np

        if random.random() > self.p:
            return im
        a = np.asarray(im).astype(np.float32)
        hi = np.percentile(a.reshape(-1, 3), self.q, axis=0) + 1e-6
        a *= (255.0 / hi)
        from PIL import Image as _I
        return _I.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def make_transform(train: bool, size: int = 224, scale=(0.5, 1.0),
                   color_aug: bool = False, wb_aug: bool = False):
    from torchvision import transforms
    if not train:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    # 舌色/苔色靠颜色判断，**不做色相抖动**，只用极轻微亮度对比度
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=scale),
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
                 preload: bool = False, cache_side: int = 256,
                 roi: str = "none", verbose: bool = False,
                 scale=(0.5, 1.0), color_aug: bool = False,
                 wb_aug: bool = False):
        self.samples = samples
        # 预载尺寸不得小于训练/评估尺寸：否则 256 缩上去再放大到 384，
        # 等于先丢细节再插值糊一遍，384 模型的指标会系统性偏低。
        cache_side = max(cache_side, size)
        self.tf = make_transform(train, size, scale, color_aug, wb_aug)
        self.arrays = None
        if preload:
            import numpy as np
            from tqdm import tqdm
            arr = np.zeros((len(samples), cache_side, cache_side, 3), dtype=np.uint8)
            bar = tqdm(samples, desc="预载入内存", leave=False,
                       disable=not verbose)
            for i, s in enumerate(bar):
                try:
                    im = Image.open(s.path).convert("RGB")
                    if roi != "none":
                        # ROI 必须在原始分辨率上做，先缩到 256 就晚了
                        from roi import tongue_roi
                        im = tongue_roi(im, roi, out_size=cache_side)
                    im = im.resize((cache_side, cache_side), Image.BILINEAR)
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
        targets["pale"] = torch.tensor(-1.0 if s.pale is None else float(s.pale))
        return x, targets


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    keys = batch[0][1].keys()
    tg = {k: torch.stack([b[1][k] for b in batch]) for k in keys}
    return xs, tg
