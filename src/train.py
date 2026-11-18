# -*- coding: utf-8 -*-
"""训练与评估。一条命令出指标 + checkpoint。

    python src/train.py --sources baidu --tag base

产物（out/<tag>/）：
  model.pt      权重 + 轴/二分类定义
  metrics.json  逐轴准确率、宏F1、逐类召回、混淆矩阵
  train.log     训练日志
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

from data import TongueDataset, build_samples, collate
from model import TongueNet
from schema import ATOM_NAME, AXES, BINARIES

REPO_MAIN = Path(r"D:/workspace/src/tcm")


@dataclass
class Cfg:
    sources: tuple[str, ...] = ("baidu",)
    epochs_stage1: int = 8
    epochs_stage2: int = 22
    bs: int = 32
    lr_head: float = 1e-3
    lr_bb: float = 2e-4
    size: int = 224
    workers: int = 0
    preload: bool = True
    roi: str = "none"
    cache_index: str = ""
    aug_scale: tuple = (0.5, 1.0)
    phone_split: str = ""
    baidu_absence_negative: tuple = ()
    init_from: str = ""
    color_aug: bool = False
    wb_aug: bool = False
    pale_head: bool = False
    heads: str = "all"
    baidu_repeat: int = 1
    backbone: str = "resnet50"      # all | axes | shape | greasy | 逗号分隔的轴名
    seed: int = 42
    tag: str = "base"
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    baidu_root: str = str(REPO_MAIN / ".cache" / "tongue_probe" / "full")
    train4_root: str = str(REPO_MAIN / "model" / "tongue")
    tmc_root: str = str(Path(r"D:/workspace/src/tongue-train/data/tmc"))
    train4_shape_only: bool = True
    out_root: str = str(Path(r"D:/workspace/src/tongue-train/out"))


def split(samples, cfg: Cfg):
    """按 (来源, 舌色) 分层划分 train/val/test。没有舌色的样本只进 train。"""
    rng = random.Random(cfg.seed)
    groups: dict[tuple, list] = defaultdict(list)
    for s in samples:
        c = s.axes.get("color")
        key = (s.source, c if c is not None else -1)
        groups[key].append(s)
    tr, va, te = [], [], []
    for key, arr in groups.items():
        arr = arr[:]
        rng.shuffle(arr)
        n = len(arr)
        n_test = int(n * cfg.test_ratio)
        n_val = int(n * cfg.val_ratio)
        te += arr[:n_test]
        va += arr[n_test:n_test + n_val]
        tr += arr[n_test + n_val:]
    return tr, va, te


def class_weights(samples, axis: str) -> torch.Tensor:
    cnt = Counter(s.axes[axis] for s in samples if s.axes.get(axis) is not None)
    n_cls = len(AXES[axis])
    w = torch.ones(n_cls)
    total = sum(cnt.values()) or 1
    for i in range(n_cls):
        c = cnt.get(i, 0)
        w[i] = (total / (n_cls * c)) ** 0.5 if c else 0.0
    return w / w[w > 0].mean()


def run_epoch(model, loader, opt, scaler, crit_axes, device, train: bool,
              heads: str = "all"):
    model.train(train)
    tot = 0.0
    nb = 0
    for x, tg in loader:
        x = x.to(device, non_blocking=True)
        tg = {k: v.to(device) for k, v in tg.items()}
        with torch.set_grad_enabled(train):
            out = model(x)
            loss = torch.zeros((), device=device)
            # 只训练指定头：axes=四轴、shape=8 个舌形、greasy=仅腻否。
            # 目的是让"单任务"与"多任务"能在同数据上单变量对比。
            toks = {t.strip() for t in str(heads).split(",") if t.strip()}
            want_axes = [ax for ax in AXES
                         if toks & {"all", "axes"} or ax in toks]
            want_bins = BINARIES if toks & {"all", "shape"} else ()
            for ax in want_axes:
                t = tg[ax]
                if (t != -100).sum() == 0:
                    continue
                loss = loss + F.cross_entropy(out[f"axis:{ax}"], t,
                                              weight=crit_axes[ax],
                                              ignore_index=-100)
            if toks & {"all", "pale"} or "pale" in toks:
                t = tg["pale"]
                mask = (t >= 0).float()
                if mask.sum() > 0:
                    bce = F.binary_cross_entropy_with_logits(
                        out["aux:pale"], t.clamp(min=0), reduction="none")
                    loss = loss + 0.5 * (bce * mask).sum() / mask.sum()
            for a in want_bins:
                t = tg[a]
                mask = (t >= 0).float()
                if mask.sum() == 0:
                    continue
                bce = F.binary_cross_entropy_with_logits(
                    out[f"bin:{a}"], t.clamp(min=0), reduction="none")
                loss = loss + (bce * mask).sum() / mask.sum()
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        tot += float(loss.detach())
        nb += 1
    return tot / max(nb, 1)


@torch.no_grad()
def evaluate(model, loader, device, tag: str = "") -> dict:
    model.eval()
    preds: dict[str, list] = defaultdict(list)
    gts: dict[str, list] = defaultdict(list)
    for x, tg in loader:
        x = x.to(device)
        out = model(x)
        for ax in AXES:
            t = tg[ax]
            keep = t != -100
            if keep.sum() == 0:
                continue
            p = out[f"axis:{ax}"].argmax(1)[keep].cpu().tolist()
            preds[ax] += p
            gts[ax] += t[keep].tolist()
        for a in BINARIES:
            t = tg[a]
            keep = t >= 0
            if keep.sum() == 0:
                continue
            p = (torch.sigmoid(out[f"bin:{a}"])[keep] >= 0.5).long().cpu().tolist()
            preds[a] += p
            gts[a] += t[keep].long().tolist()

    rep: dict[str, dict] = {}
    for ax in AXES:
        if not gts.get(ax):
            continue
        y, p = gts[ax], preds[ax]
        acc = float(np.mean(np.array(y) == np.array(p)))
        f1 = float(f1_score(y, p, average="macro", zero_division=0))
        cm = confusion_matrix(y, p, labels=list(range(len(AXES[ax])))).tolist()
        per_cls = {}
        for i, atom in enumerate(AXES[ax]):
            mask = np.array(y) == i
            per_cls[ATOM_NAME[atom]] = {
                "n": int(mask.sum()),
                "recall": float((np.array(p)[mask] == i).mean()) if mask.sum() else None,
            }
        rep[ax] = {"acc": acc, "macro_f1": f1, "n": len(y),
                   "per_class": per_cls, "confusion": cm}
    for a in BINARIES:
        if not gts.get(a):
            continue
        y, p = gts[a], preds[a]
        if len(set(y)) < 2:
            rep[a] = {"n": len(y), "note": "单一类别，指标无意义"}
            continue
        rep[a] = {"acc": float(np.mean(np.array(y) == np.array(p))),
                  "f1": float(f1_score(y, p, zero_division=0)),
                  "n": len(y), "pos": int(sum(y))}
    if tag:
        print(f"\n[{tag}]")
        for k, v in rep.items():
            name = ATOM_NAME.get(k, k)
            if "acc" in v:
                extra = (f" 宏F1 {v['macro_f1']:.3f}" if "macro_f1" in v
                         else f" F1 {v['f1']:.3f}")
                print(f"  {name:8s} acc {v['acc']:.3f}{extra}  n={v['n']}")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="baidu",
                    help="逗号分隔：baidu,train4,tmc")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--stage1", type=int, default=8)
    ap.add_argument("--stage2", type=int, default=22)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0,
                    help="Windows 上建议 0：配合预载反而更快")
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--roi", choices=["none", "center", "color", "texture"],
                    default="none", help="训练时先裁舌体 ROI")
    ap.add_argument("--cache-index", default="",
                    help="高分辨率落盘缓存索引（prepare_cache.py 产物）")
    ap.add_argument("--baidu-repeat", type=int, default=1,
                    help="百度样本重复次数（提高苔腻监督密度）")
    ap.add_argument("--backbone", default="resnet50",
                    choices=["resnet50", "resnet18", "convnext_t"])
    ap.add_argument("--heads", default="all",
                    help="all | axes | shape | greasy 或逗号组合，如 shape,greasy")
    ap.add_argument("--pale-head", action="store_true",
                    help="加「淡白 vs 非淡白」辅助二分类头（用 TongueDx Pale=0 作负例）")
    ap.add_argument("--wb-aug", action="store_true",
                    help="训练时随机施加白块法白平衡（对抗色温偏移）")
    ap.add_argument("--color-aug", action="store_true",
                    help="开启色温/亮度/饱和抖动（针对光照域偏移）")
    ap.add_argument("--init-from", default="",
                    help="从已有 checkpoint 初始化（微调用）")
    ap.add_argument("--baidu-neg", default="",
                    help="把百度集未标注视为阴性的原子 id，逗号分隔（建议只给齿痕/剥苔）")
    ap.add_argument("--phone-split", default="",
                    help="手机批受试者切分文件（把一半手机图并入训练）")
    ap.add_argument("--aug-scale", default="0.5,1.0",
                    help="RandomResizedCrop 的 scale 范围，如 0.85,1.0")
    ap.add_argument("--cache-side", type=int, default=256,
                    help="预载缓存边长，应 >= --size")
    ap.add_argument("--train4-shape-only", action="store_true", default=True)
    args = ap.parse_args()

    cfg = Cfg(sources=tuple(s.strip() for s in args.sources.split(",") if s.strip()),
              epochs_stage1=args.stage1, epochs_stage2=args.stage2,
              bs=args.bs, size=args.size, seed=args.seed,
              workers=args.workers, tag=args.tag,
              preload=not args.no_preload, roi=args.roi,
              cache_index=args.cache_index,
              aug_scale=tuple(float(x) for x in args.aug_scale.split(",")),
              phone_split=args.phone_split,
              init_from=args.init_from,
              color_aug=args.color_aug,
              wb_aug=args.wb_aug,
              pale_head=args.pale_head,
              heads=args.heads,
              baidu_repeat=args.baidu_repeat,
              backbone=args.backbone,
              baidu_absence_negative=tuple(
                  a.strip() for a in args.baidu_neg.split(",") if a.strip()),
              train4_shape_only=args.train4_shape_only)

    out = Path(cfg.out_root) / cfg.tag
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"=== tag={cfg.tag} sources={cfg.sources} device={device} ===")

    samples = build_samples(cfg)
    log(f"样本总数 {len(samples)}；来源分布 {dict(Counter(s.source for s in samples))}")
    for ax in AXES:
        c = Counter(s.axes.get(ax) for s in samples)
        log(f"  {ax}: " + ", ".join(
            f"{ATOM_NAME[a]}={c.get(i, 0)}" for i, a in enumerate(AXES[ax]))
            + f", 未标={c.get(None, 0)}")
    for a in BINARIES:
        c = Counter(s.bins.get(a) for s in samples)
        if c.get(1):
            log(f"  {ATOM_NAME[a]}: 正 {c.get(1, 0)} / 负 {c.get(0, 0)} / 未标 {c.get(None, 0)}")

    tr, va, te = split(samples, cfg)
    # 苔腻只来自百度集，5 源混训会稀释它的监督密度。
    # 必须在划分**之后**只复制训练集，否则同一张图会同时出现在 train 和 test。
    rep = int(getattr(cfg, "baidu_repeat", 1) or 1)
    if rep > 1:
        base = [s for s in tr if s.source == "baidu"]
        tr = tr + base * (rep - 1)
        print(f"  训练集百度样本 ×{rep}：{len(base)} → {len(base) * rep}"
              f"（训练集总计 {len(tr)}）")
    log(f"划分：train {len(tr)} / val {len(va)} / test {len(te)}")

    ds_tr = TongueDataset(tr, True, cfg.size, preload=cfg.preload,
                          cache_side=args.cache_side, roi=cfg.roi,
                          scale=cfg.aug_scale, color_aug=cfg.color_aug,
                          wb_aug=cfg.wb_aug)
    ds_va = TongueDataset(va, False, cfg.size, preload=cfg.preload,
                          cache_side=args.cache_side, roi=cfg.roi)
    ds_te = TongueDataset(te, False, cfg.size, preload=cfg.preload,
                          cache_side=args.cache_side, roi=cfg.roi)
    dl_tr = DataLoader(ds_tr, batch_size=cfg.bs, shuffle=True,
                       num_workers=cfg.workers, collate_fn=collate,
                       drop_last=True, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=cfg.bs * 2, shuffle=False,
                       num_workers=cfg.workers, collate_fn=collate)
    dl_te = DataLoader(ds_te, batch_size=cfg.bs * 2, shuffle=False,
                       num_workers=cfg.workers, collate_fn=collate)

    model = TongueNet(backbone=cfg.backbone, with_pale=cfg.pale_head).to(device)
    if cfg.init_from and Path(cfg.init_from).exists():
        pre = torch.load(cfg.init_from, map_location=device)
        model.load_state_dict(pre["state_dict"])
        print(f"从 {cfg.init_from} 初始化")
    crit_axes = {ax: class_weights(tr, ax).to(device) for ax in AXES}
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    best = -1.0

    for stage, epochs in ((1, cfg.epochs_stage1), (2, cfg.epochs_stage2)):
        if epochs <= 0:
            continue
        if stage == 1:
            model.freeze_until_layer2()
            log("阶段1：冻结 conv1~layer2，只训头")
        else:
            model.unfreeze()
            log("阶段2：全网络微调")
        opt = torch.optim.AdamW(model.param_groups(cfg.lr_head, cfg.lr_bb),
                                weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(1, epochs + 1):
            t0 = time.time()
            loss = run_epoch(model, dl_tr, opt, scaler, crit_axes, device, True,
                             heads=cfg.heads)
            sched.step()
            rep = evaluate(model, dl_va, device)
            # 选模型要跟着"训练了哪些头"走：单头训练时其余头是未训练的，
            # 用四轴均值当指标等于按噪声挑 epoch。
            toks = {t.strip() for t in str(cfg.heads).split(",") if t.strip()}
            if toks & {"all", "axes"}:
                key = np.mean([rep[ax]["acc"] for ax in AXES if ax in rep])
            elif toks & set(AXES):
                key = np.mean([rep[ax]["acc"] for ax in toks if ax in rep])
            else:                                  # shape（含 shape+其他组合）
                parts = [rep[b]["acc"] for b in BINARIES if b in rep]
                parts += [rep[ax]["acc"] for ax in toks if ax in rep]
                key = float(np.mean(parts))
            log(f"stage{stage} ep{ep:02d} loss {loss:.4f} | val 轴均 acc {key:.4f} "
                f"| {time.time() - t0:.0f}s")
            if key > best:
                best = key
                torch.save({"state_dict": model.state_dict(),
                            "axes": AXES, "binaries": BINARIES,
                            "cfg": cfg.__dict__}, out / "model.pt")
                log(f"  ↑ 新最优，已保存（val 轴均 acc {key:.4f}）")

    ckpt = torch.load(out / "model.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test_rep = evaluate(model, dl_te, device, "test")
    metrics = {"tag": cfg.tag, "sources": list(cfg.sources), "roi": cfg.roi,
               "size": cfg.size,
               "n": {"train": len(tr), "val": len(va), "test": len(te)},
               "best_val_axis_acc": best, "test": test_rep}
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"完成，产物在 {out}")


if __name__ == "__main__":
    main()
