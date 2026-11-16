# -*- coding: utf-8 -*-
"""由实测指标派生 recognition_cap，替换手写常量。

    python src/derive_caps.py --ckpt-dir out/baidu_v1

输出 out/<tag>/caps.json：{atom_id: 0.0|0.5|1.0}

规则（与主仓决策文档 §5.3 一致）：
- 轴：轴 acc ≥ 0.85 且该类 recall ≥ 0.70 → 1.0；轴 acc ≥ 0.85 但该类 recall < 0.70 → 0.5
      0.65 ≤ 轴 acc < 0.85 → 0.5；轴 acc < 0.65 → 0.0
- 二分类：F1 ≥ 0.75 → 1.0；0.50 ≤ F1 < 0.75 → 0.5；否则 0.0；未训练（单一类别）→ 0.0
- 「非腻」是阴性占位，不输出原子，不进 caps
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from schema import ATOM_NAME, AXES, BINARIES


def cap_for_axis(rep: dict, atom: str) -> float:
    """轴准确率只决定上限，具体原子看**该类自己**的召回与样本量。

    v1 的教训：舌绛全类召回 0.00，却因为轴 acc 0.696 被给了 0.5——
    轴整体还行不代表每个类都行。样本 < 20 的一律封顶 0.5，不吹。
    """
    acc = rep["acc"]
    info = (rep.get("per_class", {}).get(ATOM_NAME[atom], {}) or {})
    rec = info.get("recall")
    n = info.get("n") or 0
    if acc < 0.65:
        return 0.0
    if rec is None or n < 10:
        return 0.0
    cap = 1.0 if (acc >= 0.85 and rec >= 0.70) else 0.5
    if rec < 0.20:
        return 0.0
    if n < 20:                      # 统计不牢，最多给半档
        cap = min(cap, 0.5)
    return cap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    args = ap.parse_args()
    d = Path(args.ckpt_dir)
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    test = metrics["test"]

    caps: dict[str, float] = {}
    rows: list[str] = []
    for ax, atoms in AXES.items():
        rep = test.get(ax)
        for atom in atoms:
            if atom == "L1-T998":
                continue
            cap = cap_for_axis(rep, atom) if rep else 0.0
            caps[atom] = cap
            rec = ((rep or {}).get("per_class", {}).get(ATOM_NAME[atom], {}) or {}).get("recall")
            rows.append(f"{ATOM_NAME[atom]:8s} {atom}  轴acc "
                        f"{(rep or {}).get('acc', 0):.3f}  类recall "
                        f"{'—' if rec is None else f'{rec:.2f}'}  → cap {cap}")
    for a in BINARIES:
        rep = test.get(a)
        if rep and "f1" in rep:
            f1 = rep["f1"]
            cap = 1.0 if f1 >= 0.75 else (0.5 if f1 >= 0.50 else 0.0)
            # 舌形头只在 train4 同源测试集上验证过。实测它在百度集上
            # 判「有」的比例：齿痕 65%、裂纹 48%、瘀点 31%——远超自然人群，
            # 是训练集阳性富集（裂纹 55%、苔厚 68%）导致的**先验漂移**。
            # 这类证据跨源不可信，一律封顶 0.5，等 TMC/真实照片校准再放开。
            cap = min(cap, 0.5)
            note = f"F1 {f1:.3f} n={rep['n']} 正类 {rep.get('pos')}（仅同源验证）"
        else:
            cap = 0.0
            note = "未训练（无负样本或未接入数据）"
        caps[a] = cap
        rows.append(f"{ATOM_NAME[a]:8s} {a}  {note}  → cap {cap}")

    (d / "caps.json").write_text(json.dumps(caps, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print("\n".join(rows))
    print(f"\n写入 {d / 'caps.json'}")
    print("可直接合并进主仓 knowledge.json 的 symptoms[*].recognition_cap")


if __name__ == "__main__":
    main()
