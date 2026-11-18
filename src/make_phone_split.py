# -*- coding: utf-8 -*-
"""把手机批按**受试者**对半切，供「一半训练、一半测试」用。

文件名形如 `1000_1.jpg`，前缀是受试者编号：3,311 张来自 3,000 人，
其中 311 人有两张。按图片随机切会让同一人的两张分到两边、造成泄漏，
所以这里按受试者编号切。

    python src/make_phone_split.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import _is_phone_capture  # noqa: E402

T4 = Path(r"D:/workspace/src/tcm/model/tongue")
OUT = Path(r"D:/workspace/src/tongue-train/configs/phone_split.json")


def main() -> None:
    rows = [json.loads(l) for l in open(T4 / "emb" / "train4.jsonl", encoding="utf-8")]
    phone = [r for r in rows
             if (T4 / r["image_path"]).exists()
             and _is_phone_capture(T4 / r["image_path"])]
    subs = sorted({Path(r["image_path"]).stem.split("_")[0] for r in phone})
    # 交替分配：确定性、且不需要随机种子
    train_subs = set(subs[::2])
    train = [r["image_path"] for r in phone
             if Path(r["image_path"]).stem.split("_")[0] in train_subs]
    test = [r["image_path"] for r in phone
            if Path(r["image_path"]).stem.split("_")[0] not in train_subs]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "train_subjects": sorted(train_subs),
        "test_subjects": sorted(set(subs) - train_subs),
        "n_train_images": len(train),
        "n_test_images": len(test),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"受试者 {len(subs)}：训练 {len(train_subs)} 人 / 测试 {len(subs)-len(train_subs)} 人")
    print(f"图片：训练 {len(train)} / 测试 {len(test)} → {OUT}")


if __name__ == "__main__":
    main()
