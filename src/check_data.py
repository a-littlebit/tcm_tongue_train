# -*- coding: utf-8 -*-
"""检查放置目录里的数据是否可被训练脚本正确读取。

    python src/check_data.py

会逐个来源报告：找到多少图、标签从哪来、每种原子多少张。
放错目录或解压不完整时，这里的数字会明显不对。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import from_baidu, from_tmc, from_train4  # noqa: E402
from schema import ATOM_NAME, AXES, BINARIES       # noqa: E402

ROOT = Path(r"D:/workspace/src/tongue-train")
MAIN = Path(r"D:/workspace/src/tcm")


def report(tag: str, samples) -> None:
    print(f"\n[{tag}] 样本 {len(samples)}")
    if not samples:
        print("  （空）目录可能不对，或尚未下载")
        return
    for ax in AXES:
        c = Counter(s.axes.get(ax) for s in samples)
        line = ", ".join(f"{ATOM_NAME[a]}={c.get(i, 0)}"
                         for i, a in enumerate(AXES[ax]))
        print(f"  轴 {ax:11s} {line}, 未标={c.get(None, 0)}")
    for a in BINARIES:
        c = Counter(s.bins.get(a) for s in samples)
        if c.get(1) or c.get(0):
            print(f"  二分类 {ATOM_NAME[a]:6s} 正 {c.get(1, 0):5d} / "
                  f"负 {c.get(0, 0):5d} / 未标 {c.get(None, 0):5d}")


def scan_tmc_raw(root: Path) -> None:
    """下载后先看目录长什么样，便于发现解压层级不对。"""
    if not root.exists():
        print(f"\n[TMC] 目录不存在：{root}")
        return
    jsons = list(root.rglob("*.json"))
    imgs = list(root.rglob("*.jpg")) + list(root.rglob("*.jpeg"))
    print(f"\n[TMC 原始扫描] {root}")
    print(f"  json {len(jsons)} 个 / jpg {len(imgs)} 张")
    coco = []
    for p in jsons:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "images" in d and "annotations" in d:
            coco.append((p, len(d["images"]), len(d["annotations"]),
                         [c.get("name") for c in d.get("categories", [])][:6]))
    if not coco:
        print("  未找到 COCO 标注（含 images/annotations 的 json）")
        return
    for p, ni, na, cats in coco[:6]:
        print(f"  {p.relative_to(root)}: images {ni}, annotations {na}")
        print(f"    categories 前 6 个：{cats}")


def main() -> None:
    print("=" * 70)
    print("数据检查")
    print("=" * 70)

    baidu = from_baidu(MAIN / ".cache" / "tongue_probe" / "full")
    report("百度舌象集（四轴完整）", baidu)

    t4 = from_train4(MAIN / "model" / "tongue")
    report("train4（舌形二分类）", t4)

    tmc_root = ROOT / "data" / "tmc"
    scan_tmc_raw(tmc_root)
    tmc = from_tmc(tmc_root)
    report("TMC-Tongue（补齐舌滑/胖大/剥落）", tmc)

    print("\n" + "=" * 70)
    print("可训性判断")
    print("=" * 70)
    for ax in AXES:
        n = sum(1 for s in baidu + tmc if s.axes.get(ax) is not None)
        print(f"  轴 {ax:11s} 有标注 {n:5d} 张 "
              f"{'✓' if n >= 200 else '⚠ 偏少'}")
    for a in BINARIES:
        pos = sum(1 for s in baidu + t4 + tmc if s.bins.get(a) == 1)
        neg = sum(1 for s in baidu + t4 + tmc if s.bins.get(a) == 0)
        if pos and neg:
            print(f"  二分类 {ATOM_NAME[a]:6s} 正 {pos:5d} / 负 {neg:5d} ✓")
        elif pos:
            print(f"  二分类 {ATOM_NAME[a]:6s} 正 {pos:5d} / 负 0 "
                  f"⚠ 只有正例，无法训练")
        else:
            print(f"  二分类 {ATOM_NAME[a]:6s} 无样本")


if __name__ == "__main__":
    main()
