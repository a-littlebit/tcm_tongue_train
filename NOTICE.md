# 数据来源与许可

本项目使用了多个公开/申请获取的舌象数据集，各自许可不同。对外发布模型或结果时
请遵守下列条款；**其中 TongueDx 为 CC-BY-NC-SA 4.0，仅限非商业用途且必须署名**。

## TongueDx（`data/tonguedx/`）

- 来源：香港理工大学 / 新加坡管理大学，经申请获取（<https://github.com/tonguedx/tonguedx>）
- 许可：**CC-BY-NC-SA 4.0**
  - 禁止商业使用
  - 允许修改与再标注，衍生数据须沿用同一许可
  - 必须署名并引用原文
- **引用要求（使用本数据集或其衍生物时必须注明）**：

  > Y. Chen, S. S. Ho, C. Xu, Y. J. Xie, W.-F. Yeung, S. He, and J. Qin,
  > "Dr. Tongue: Sign-Oriented Multi-label Detection for Remote Tongue Diagnosis,"
  > Proceedings of the AAAI Conference on Artificial Intelligence, vol. 39, no. 2,
  > pp. 2302–2310, Apr. 2025. DOI: 10.1609/aaai.v39i2.32230

- 规模与用途：4,650 名受试者 / 6,344 张原图（含 `seg/` 舌体分割版），
  8 个二值属性；官方 `test.csv`（895 人）在本项目中作为**留出测试集**，不参与训练。
- 本项目的近似映射（见 `src/data.py::from_tonguedx`）：
  `Spot→点刺`、`FurYellow=0→苔白`、`TonguePale` 只取阳性（阴性分不清淡红/红）。

## TMC-Tongue（`data/tmc/`）

- 通过 Kaggle 同名数据集获取，原始发布为 Dryad（CC0）。

## 百度舌象集 / train4

- 内部整理，未对外分发；本仓库不包含这两个数据集的原始图像。

## 模型权重

`out/*/model.pt` 由上述数据训练得到。因 TongueDx 为 NC 许可，
**含其训练所得的权重不得用于商业用途**。
