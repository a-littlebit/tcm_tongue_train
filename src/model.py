# -*- coding: utf-8 -*-
"""ResNet50 + 多轴头。轴内 softmax，二分类头用 sigmoid。"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from schema import AXES, BINARIES


class TongueNet(nn.Module):
    def __init__(self, dropout: float = 0.2):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
        )
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat = backbone.fc.in_features          # 2048
        self.drop = nn.Dropout(dropout)
        self.axis_heads = nn.ModuleDict(
            {ax: nn.Linear(feat, len(atoms)) for ax, atoms in AXES.items()})
        self.bin_heads = nn.ModuleDict(
            {a: nn.Linear(feat, 1) for a in BINARIES})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        g = self.drop(torch.flatten(self.pool(h), 1))
        out = {f"axis:{k}": v(g) for k, v in self.axis_heads.items()}
        out.update({f"bin:{k}": v(g).squeeze(1) for k, v in self.bin_heads.items()})
        return out

    def freeze_until_layer2(self) -> None:
        for p in list(self.stem.parameters()) + list(self.layer1.parameters()) \
                + list(self.layer2.parameters()):
            p.requires_grad = False

    def unfreeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def param_groups(self, lr_head: float, lr_bb: float):
        head_ids = {id(p) for m in (self.axis_heads, self.bin_heads)
                    for p in m.parameters()}
        head = [p for p in self.parameters() if id(p) in head_ids]
        bb = [p for p in self.parameters() if id(p) not in head_ids]
        return [{"params": head, "lr": lr_head},
                {"params": bb, "lr": lr_bb}]
