# -*- coding: utf-8 -*-
"""少量真实照片的最低限度验收（10 张起）。

两步走：

1) 预测，导出一张待填表：
     python src/review.py --dir data/real --ckpt out/v5_nophone/model.pt
   → 生成 data/real/review.csv，列有 file / 预测值 / 空着的 truth_* 列

2) 人工把真值填进 truth_* 列（只用填 4 列，看照片一眼就能填），然后统计：
     python src/review.py --score data/real/review.csv

不需要 50–100 张。10–20 张足够回答一个问题：
**模型在真实手机照片上还认得出来吗？**——这与"准确率是多少"是两件事，
但后者需要上百张，前者 10 张就能看出有没有崩。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from predict import infer  # noqa: E402
from schema import AXES, ATOM_NAME  # noqa: E402

AXIS_CN = {"color": "舌色", "coat_color": "苔色",
           "thickness": "厚薄", "greasy": "腻否"}
OPTIONS = {
    "color": ["舌淡红", "舌淡", "舌红", "舌绛", "舌青紫"],
    "coat_color": ["苔白", "苔黄", "苔灰黑"],
    "thickness": ["苔薄", "苔厚"],
    "greasy": ["苔腻", "不腻"],
}


def do_predict(folder: Path, ckpt: str, thr: str | None, size: int) -> None:
    files = sorted(p for p in folder.rglob("*")
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if not files:
        sys.exit(f"{folder} 里没有图片")
    rows = []
    for p in files:
        atoms, probs = infer(str(p), ckpt, size, {}, with_shape=False)
        top = {a["atom_id"]: a for a in atoms}
        row = {"file": p.name}
        for ax in AXES:
            got = [(n, v) for n, v in probs[ax].items()]
            best = max(got, key=lambda x: x[1])
            row[f"pred_{ax}"] = best[0]
            row[f"conf_{ax}"] = f"{best[1]:.2f}"
            row[f"truth_{ax}"] = ""
        row["备注"] = ""
        rows.append(row)
    out = folder / "review.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"已写 {out}（{len(rows)} 张）")
    print("\n下一步：打开这个 CSV，在 truth_* 列填真值。可选值：")
    for ax, opts in OPTIONS.items():
        print(f"  truth_{ax}: {' / '.join(opts)}")
    print("填完运行： python src/review.py --score " + str(out))


def do_score(path: Path) -> None:
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    total = Counter()
    ok = Counter()
    miss = Counter()
    for r in rows:
        for ax in AXES:
            t = (r.get(f"truth_{ax}") or "").strip()
            if not t:
                miss[ax] += 1
                continue
            total[ax] += 1
            ok[ax] += (t == (r.get(f"pred_{ax}") or "").strip())
    if not total:
        sys.exit("truth_* 列还没填")
    print(f"样本 {len(rows)} 张\n")
    print(f"{'轴':6s} {'已填':>5s} {'正确':>5s} {'一致率':>7s}")
    for ax in AXES:
        if total[ax]:
            print(f"{AXIS_CN[ax]:6s} {total[ax]:5d} {ok[ax]:5d} "
                  f"{ok[ax] / total[ax]:7.1%}")
        else:
            print(f"{AXIS_CN[ax]:6s} 未填")
    print("\n注：一致率≠准确率。真值是你自己看照片填的，属于单人判断；"
          "它的价值是看「模型会不会离谱」，不是给论文报指标。")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="真实照片目录")
    ap.add_argument("--ckpt", default=str(Path(__file__).resolve().parents[1]
                                          / "out" / "v5_nophone" / "model.pt"))
    ap.add_argument("--thr", default=None)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--score", help="填完真值后统计")
    args = ap.parse_args()
    if args.score:
        do_score(Path(args.score))
    elif args.dir:
        do_predict(Path(args.dir), args.ckpt, args.thr, args.size)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
