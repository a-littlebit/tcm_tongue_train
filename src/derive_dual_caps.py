# -*- coding: utf-8 -*-
"""把双模型方案各头的 cap 合成一份 dual_caps.json。

规则：每个头用哪个模型（与 predict_dual 的映射一致），就取那个模型的 cap；
"avg" 的头取两者较高者（平均不会差于单个，取高是合理的保守上界）。

    python src/derive_dual_caps.py
"""
import json
from pathlib import Path

OUT = Path(r"D:/workspace/src/tongue-train/out")
AXIS_SRC = {"color": "avg", "coat_color": "avg",
            "thickness": "avg", "greasy": "224"}
BIN_SRC = {"L1-T007": "384", "L1-T010": "384",
           "L1-T008": "avg", "L1-T009": "avg"}
DEFAULT_BIN = "384"


def main() -> None:
    c224 = json.loads((OUT / "v5_nophone" / "caps.json").read_text(encoding="utf-8"))
    c384 = json.loads((OUT / "v17_tdx" / "caps.json").read_text(encoding="utf-8"))
    merged: dict[str, float] = {}
    basis: dict[str, str] = {}

    for atom in set(c224) | set(c384):
        merged[atom] = max(c224.get(atom, 0.0), c384.get(atom, 0.0))
        basis[atom] = "双模型（224+384）合成，取两者较高"

    # 单模型头覆盖
    for atom, src in BIN_SRC.items():
        merged[atom] = c384[atom] if src == "384" else max(
            c224.get(atom, 0.0), c384.get(atom, 0.0))
        basis[atom] = f"舌形头用 {src}"

    (OUT / "dual_caps.json").write_text(
        json.dumps({"caps": merged, "basis": basis}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    for k in sorted(merged):
        print(f"  {k} {merged[k]}")
    print(f"\n写入 {OUT / 'dual_caps.json'}")


if __name__ == "__main__":
    main()
