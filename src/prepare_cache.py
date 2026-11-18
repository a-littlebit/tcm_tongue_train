# -*- coding: utf-8 -*-
"""把三个数据源的图统一缩到 448px 落盘，供高分辨率训练读盘用。

为什么需要：10,872 张图常驻内存 384² 要 4.8 GB、448² 要 6.5 GB，
本机可用 8.6 GB，很容易 OOM。改成落盘缓存后内存占用只有几百 MB，
而且 384/448 两次实验可以共用同一份缓存。

    python src/prepare_cache.py --side 448

产物：
  .cache/px448/<hash>.jpg      统一短边? 不——按长边等比缩到 side，再居中补边
  .cache/px448/index.json      {原图绝对路径: 缓存绝对路径}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(r"D:/workspace/src/tongue-train")
SOURCES = [
    Path(r"D:/workspace/src/tcm/.cache/tongue_probe/full"),   # 百度
    Path(r"D:/workspace/src/tongue-train/data/tmc"),               # TMC
    Path(r"D:/workspace/src/tcm/model/tongue/origin"),         # train4
    Path(r"D:/workspace/src/tongue-train/data/tonguedx/TongueDx2/release/origin"),  # TongueDx
]


def all_images() -> list[Path]:
    out: list[Path] = []
    for root in SOURCES:
        if not root.exists():
            print(f"  [跳过] 不存在 {root}")
            continue
        for p in root.rglob("*.jpg"):
            if "拍摄不规范" in str(p):
                continue
            out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=448)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（自检用）")
    args = ap.parse_args()

    dst = ROOT / ".cache" / f"px{args.side}"
    dst.mkdir(parents=True, exist_ok=True)
    index_path = dst / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}

    files = all_images()
    if args.limit:
        files = files[:args.limit]
    print(f"待处理 {len(files)} 张 → {dst}")
    done = skipped = failed = 0
    for i, p in enumerate(files, 1):
        key = str(p.resolve()).lower()
        if key in index and Path(index[key]).exists():
            skipped += 1
            continue
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail((args.side, args.side), Image.BICUBIC)
            name = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20] + ".jpg"
            out = dst / name
            im.save(out, quality=args.quality)
            index[key] = str(out)
            done += 1
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"  [失败] {p.name}: {e}")
        if i % 1000 == 0:
            print(f"  {i}/{len(files)}  新增 {done} 跳过 {skipped} 失败 {failed}",
                  flush=True)
            index_path.write_text(json.dumps(index, ensure_ascii=False),
                                  encoding="utf-8")

    index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"完成：新增 {done}，跳过 {skipped}，失败 {failed}，索引 {len(index)} 条 → {index_path}")


if __name__ == "__main__":
    main()
