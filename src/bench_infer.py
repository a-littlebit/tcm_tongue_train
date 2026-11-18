# -*- coding: utf-8 -*-
"""双模型推理的延迟与显存实测。

对比：
  单 224 / 单 384 / 双串行 / 双并行（两个 CUDA stream）
指标：
  权重常驻显存、单次峰值显存、bs=1 延迟（交替测量，消除顺序偏差）、
  批量吞吐、端到端（含解码与预处理）

    python src/bench_infer.py
"""
from __future__ import annotations

import statistics
import time
from pathlib import Path

import torch
from PIL import Image

from data import make_transform
from model import TongueNet

OUT = Path(r"D:/workspace/src/tongue-train/out")
DIR224 = OUT / "v5_nophone"
DIR384 = OUT / "v8_384"
SAMPLE = Path(r"D:/workspace/src/tcm/.cache/tongue_probe/full/舌象/红舌黄苔")

torch.backends.cudnn.benchmark = True


def load(d: Path):
    ck = torch.load(d / "model.pt", map_location="cuda")
    m = TongueNet().to("cuda")
    m.load_state_dict(ck["state_dict"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, int((ck.get("cfg") or {}).get("size", 224))


def interleaved(fns: dict, rounds: int = 20, warmup: int = 8) -> dict:
    """交替跑多个场景：先跑的那个会吃 JIT/缓存冷启动，单独测会偏慢。"""
    for _ in range(warmup):
        for fn in fns.values():
            fn()
    torch.cuda.synchronize()
    acc = {k: [] for k in fns}
    for _ in range(rounds):
        for k, fn in fns.items():
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            acc[k].append((time.perf_counter() - t0) * 1000)
    out = {}
    for k, v in acc.items():
        v.sort()
        out[k] = (statistics.mean(v), v[int(len(v) * 0.95) - 1])
    return out


def peak_vram(fn) -> tuple[float, float]:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e9, base / 1e9


@torch.inference_mode()
def main() -> None:
    print(f"GPU: {torch.cuda.get_device_name(0)}  "
          f"总显存 {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    m224, s224 = load(DIR224)
    one = torch.cuda.memory_allocated()
    m384, s384 = load(DIR384)
    two = torch.cuda.memory_allocated()
    print("== 权重常驻 ==")
    print(f"  单模型 {(one - base) / 1e6:.0f} MB   双模型 {(two - base) / 1e6:.0f} MB")

    x224 = torch.randn(1, 3, s224, s224, device="cuda")
    x384 = torch.randn(1, 3, s384, s384, device="cuda")
    st1, st2 = torch.cuda.Stream(), torch.cuda.Stream()

    def serial():
        m224(x224)
        m384(x384)

    def parallel():
        with torch.cuda.stream(st1):
            m224(x224)
        with torch.cuda.stream(st2):
            m384(x384)
        torch.cuda.current_stream().wait_stream(st1)
        torch.cuda.current_stream().wait_stream(st2)

    res = interleaved({"单224": lambda: m224(x224),
                       "单384": lambda: m384(x384),
                       "双串行": serial,
                       "双并行": parallel})
    print("\n== bs=1 单张延迟（毫秒，交替 20 轮）==")
    for k, (m_, p_) in res.items():
        print(f"  {k:6s} 均值 {m_:5.2f}  p95 {p_:5.2f}")
    d = res["双并行"][0] - res["双串行"][0]
    print(f"  并行比串行 {d:+.2f} ms（{100 * d / res['双串行'][0]:+.0f}%）")

    print("\n== 单次调用峰值显存（bs=1）==")
    for k, fn in (("单224", lambda: m224(x224)), ("单384", lambda: m384(x384)),
                  ("双串行", serial), ("双并行", parallel)):
        pk, bs_ = peak_vram(fn)
        print(f"  {k:6s} {pk:5.2f} GB（权重+上下文 {bs_:5.2f} GB）")

    print("\n== 批量吞吐 ==")
    for bs in (8, 16):
        y224 = torch.randn(bs, 3, s224, s224, device="cuda")
        y384 = torch.randn(bs, 3, s384, s384, device="cuda")

        def d_serial():
            m224(y224)
            m384(y384)

        def d_parallel():
            with torch.cuda.stream(st1):
                m224(y224)
            with torch.cuda.stream(st2):
                m384(y384)
            torch.cuda.current_stream().wait_stream(st1)
            torch.cuda.current_stream().wait_stream(st2)

        r = interleaved({"单224": lambda: m224(y224),
                         "单384": lambda: m384(y384),
                         "双串行": d_serial,
                         "双并行": d_parallel}, rounds=8, warmup=3)
        # 双模型每张图要过两次前向，吞吐按「图片数」算，不按前向次数
        for tag, (m_, _) in r.items():
            print(f"  bs={bs:2d} {tag:6s} {m_:7.1f} ms/批 → {bs / (m_ / 1000):7.1f} 图/秒")
        pk, _ = peak_vram(d_serial)
        print(f"        峰值显存（双串行 bs={bs}）{pk:.2f} GB")

    files = sorted(SAMPLE.rglob("*.jpg"))[:20]
    if files:
        tf224, tf384 = make_transform(False, s224), make_transform(False, s384)
        lat = []
        for f in files:
            t0 = time.perf_counter()
            img = Image.open(f).convert("RGB")
            a, b = tf224(img)[None].to("cuda"), tf384(img)[None].to("cuda")
            m224(a)
            m384(b)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
        lat.sort()
        print(f"\n== 端到端（解码 + 两次预处理 + 双模型串行，n={len(lat)}）==")
        print(f"  均值 {statistics.mean(lat):.1f} ms  p95 {lat[int(len(lat) * 0.95) - 1]:.1f} ms")


if __name__ == "__main__":
    main()
