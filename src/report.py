# -*- coding: utf-8 -*-
"""把测试指标翻译成「对辨证有什么用」。

    python src/report.py --ckpt-dir out/v1

输出三段：
1. 逐轴指标 + 多数类基线（判断是否真学到东西）
2. 逐原子 cap（0/0.5/1.0）
3. 23 个证型的舌象可及率（cap 折算），指出谁还缺
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from schema import ATOM_NAME, AXES

KB_DIR = Path(r"D:/workspace/src/tcm/knowledge")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    args = ap.parse_args()
    d = Path(args.ckpt_dir)
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    caps = json.loads((d / "caps.json").read_text(encoding="utf-8"))
    test = metrics["test"]
    n = metrics["n"]

    print("=" * 72)
    print(f"一、测试集指标（{metrics['tag']}，来源 {metrics['sources']}）")
    print(f"    train {n['train']} / val {n['val']} / test {n['test']}")
    print("=" * 72)
    base = {"color": 0.619, "coat_color": 0.701, "thickness": 0.606, "greasy": 0.717}
    for ax, atoms in AXES.items():
        rep = test.get(ax)
        if not rep:
            print(f"  {ax}: 无标注")
            continue
        delta = rep["acc"] - base.get(ax, 0)
        flag = "✓" if delta > 0.05 else ("≈" if delta > 0 else "✗")
        print(f"  {ax:11s} acc {rep['acc']:.3f} 宏F1 {rep.get('macro_f1', 0):.3f} "
              f"| 基线 {base.get(ax, 0):.3f} | {delta:+.3f} {flag}")
        for name, v in (rep.get("per_class") or {}).items():
            r = v.get("recall")
            print(f"      {name:8s} n={v['n']:4d} recall "
                  f"{'—' if r is None else f'{r:.3f}'}")

    print()
    print("=" * 72)
    print("二、二分类头（来自 train4 的完整正负标注）")
    print("=" * 72)
    for k, v in test.items():
        if k in AXES:
            continue
        name = ATOM_NAME.get(k, k)
        if "f1" in v:
            print(f"  {name:8s} acc {v['acc']:.3f} F1 {v['f1']:.3f} "
                  f"n={v['n']} 正类 {v.get('pos')} → cap {caps.get(k)}")
        else:
            print(f"  {name:8s} {v.get('note', '')} → cap {caps.get(k)}")

    print()
    print("=" * 72)
    print("三、证型舌象覆盖：哪些原子是「模型拿不到」的")
    print("=" * 72)
    print("  注：主仓里 cap 是分母归一，0.5 只表示弱证据，仍可参与判定；")
    print("      真正致命的是 cap=0（该原子根本输出不了）。")
    print()
    kb = json.loads((KB_DIR / "syndromes.json").read_text(encoding="utf-8"))
    rows = []
    for syn in kb["syndromes"]:
        t = syn.get("tongue") or {}
        need = []
        for axis in ("color", "coating", "shape"):
            for a in (t.get(axis) or {}).get("atoms") or []:
                if a not in need:
                    need.append(a)
        if not need:
            continue
        dead = [ATOM_NAME.get(a, a) for a in need if caps.get(a, 0.0) == 0.0]
        rows.append((syn["name"], len(need) - len(dead), len(need), dead))
    rows.sort(key=lambda r: (r[1] - r[2], r[0]))
    for name, ok, total, dead in rows:
        tag = "满覆盖" if ok == total else "缺"
        print(f"  {name:18s} {ok}/{total}  {tag}"
              + (f"   拿不到：{'、'.join(dead)}" if dead else ""))
    full = sum(1 for r in rows if r[1] == r[2])
    print()
    print(f"  满覆盖 {full} / {len(rows)} 个证型")
    print("  （对比：旧 15 标签模型 13/23，缺 苔薄7证型、舌淡红、苔剥落2、苔滑+胖大）")


if __name__ == "__main__":
    main()
