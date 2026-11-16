# -*- coding: utf-8 -*-
"""夜间批量实验编排：一条命令跑完分辨率阶梯 + ROI 对照，最后写报告。

    python src/night_run.py

设计原则：
- 每一步独立 try/except，前一步失败不影响后续（失败会记进日志）
- 所有输出 tee 到 out/night.log，便于中断后查看进度
- 结果统一从 metrics.json 与评测输出汇总成 out/NIGHT_REPORT.md
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
OUT = ROOT / "out"
PY = sys.executable
CACHE = str(ROOT / ".cache" / "px448" / "index.json")
LOG = OUT / "night.log"
LOG.parent.mkdir(parents=True, exist_ok=True)

COMMON = ["--sources", "baidu,tmc,train4", "--cache-index", CACHE,
          "--no-preload", "--workers", "4", "--stage1", "4", "--stage2", "10"]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(tag: str, args: list[str]) -> tuple[bool, str]:
    """跑一个子进程，输出同时进日志。返回 (成功?, 输出尾部)。"""
    log(f"START {tag}: {' '.join(args[:6])} ...")
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"\n===== {tag} =====\n")
    try:
        p = subprocess.run([PY] + args, cwd=SRC, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
    except Exception as e:
        log(f"FAIL  {tag}: {e}")
        return False, str(e)
    tail = (p.stdout or "")[-4000:]
    with open(LOG, "a", encoding="utf-8") as f:
        f.write((p.stdout or "")[-20000:])
        if p.stderr:
            f.write("\n[stderr]\n" + p.stderr[-4000:])
    ok = p.returncode == 0
    log(f"{'OK  ' if ok else 'FAIL'} {tag}  {time.time() - t0:.0f}s")
    return ok, tail


def eval_all(tag: str, ckpt_dir: str, phone_roi: str = "none") -> str:
    """域内按来源 + 手机批，各跑一次，返回拼接输出。"""
    outs = []
    ok, o1 = run(f"{tag}:eval_by_source",
                 ["eval_by_source.py", "--ckpt-dir", ckpt_dir])
    outs.append(f"### {tag} 按来源\n```\n{o1.splitlines()[-14:] and chr(10).join(o1.splitlines()[-14:])}\n```")
    ok, o2 = run(f"{tag}:eval_phone",
                 ["eval_phone.py", "--ckpt", f"{ckpt_dir}/model.pt",
                  "--roi", phone_roi])
    keep = [l for l in o2.splitlines() if any(k in l for k in
            ("齿痕", "舌裂纹", "瘀点", "瘀斑", "胖大", "点刺", "苔滑"))]
    outs.append(f"### {tag} 手机批（ROI={phone_roi}）\n```\n" + "\n".join(keep) + "\n```")
    return "\n".join(outs)


# 显存实测：384@bs24 峰值 6.31 GB、448@bs16 5.72 GB、448@bs20 7.12 GB（上限 8.19）。
# 留足余量：384 用 bs16、448 用 bs12。
STEPS = [
    ("cache448", ["prepare_cache.py", "--side", "448"], None),
    ("train_v8_384", ["train.py"] + COMMON + ["--tag", "v8_384",
                                              "--size", "384", "--bs", "16"], "v8_384"),
    ("train_v9_448", ["train.py"] + COMMON + ["--tag", "v9_448",
                                              "--size", "448", "--bs", "12"], "v9_448"),
    ("train_v10_384c", ["train.py"] + COMMON + ["--tag", "v10_384_center",
                                                "--size", "384", "--bs", "16",
                                                "--roi", "center"], "v10_384_center"),
    ("train_v11_448c", ["train.py"] + COMMON + ["--tag", "v11_448_center",
                                                "--size", "448", "--bs", "12",
                                                "--roi", "center"], "v11_448_center"),
]


def main() -> None:
    log("=" * 60)
    log("夜间批量实验开始")
    results: dict[str, bool] = {}
    sections: list[str] = []

    for tag, args, tag_dir in STEPS:
        if tag_dir and (OUT / tag_dir / "metrics.json").exists():
            log(f"SKIP {tag}：已有 {tag_dir}/metrics.json")
            results[tag] = True
            continue
        ok, _ = run(tag, args)
        results[tag] = ok

    for tag, roi in (("v8_384", "none"), ("v9_448", "none"),
                     ("v10_384_center", "center"), ("v11_448_center", "center")):
        d = OUT / tag
        if not (d / "metrics.json").exists():
            log(f"SKIP {tag}：没有 metrics.json")
            continue
        ok, _ = run(f"{tag}:caps", ["derive_caps.py", "--ckpt-dir", str(d)])
        sections.append(eval_all(tag, str(d), roi))

    # 汇总
    rows = []
    for tag in ("v5_nophone", "v8_384", "v9_448", "v10_384_center", "v11_448_center"):
        p = OUT / tag / "metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        t = m["test"]
        rows.append({
            "tag": tag, "size": m.get("size", 224), "roi": m.get("roi", "none"),
            "val": round(m.get("best_val_axis_acc", 0), 4),
            "color": round(t.get("color", {}).get("acc", 0), 3),
            "coat": round(t.get("coat_color", {}).get("acc", 0), 3),
            "thick": round(t.get("thickness", {}).get("acc", 0), 3),
            "greasy": round(t.get("greasy", {}).get("acc", 0), 3),
        })

    md = ["# 夜间实验报告", "",
          f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}", "",
          "## 一、域内测试集（按来源分层）", "",
          "| 版本 | 输入 | ROI | val轴均 | 舌色 | 苔色 | 厚薄 | 腻否 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['tag']} | {r['size']} | {r['roi']} | {r['val']} | "
                  f"{r['color']} | {r['coat']} | {r['thick']} | {r['greasy']} |")
    md += ["", "## 二、手机批（训练未见，3,311 张）", ""]
    md += sections
    md += ["", "## 三、步骤状态", ""]
    for k, v in results.items():
        md.append(f"- {k}: {'OK' if v else 'FAIL'}")

    report = OUT / "NIGHT_REPORT.md"
    report.write_text("\n".join(md), encoding="utf-8")
    log(f"报告已写 {report}")


if __name__ == "__main__":
    main()
