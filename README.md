# 舌象识别训练（隔离项目）

与主仓 `D:\workspace\src\tcm` **完全隔离**：独立目录、独立 git、产物只落在本目录
`out/`。主仓只通过两个约定与本项目交互——读它的 `knowledge.json` 原子表、
吃本项目 `predict.py --json` 的输出。训练出任何问题都不会影响主仓代码。

## 为什么重训

主仓决策文档（`tcm/docs/superpowers/specs/2026-11-16-tongue-model-decision.md`）实测：
队友那版 15 标签 + kNN 检索，跨数据集舌色准确率 **15.6%**（多数类基线 61.9%），
把「淡红舌薄白苔」判成「舌尖边红 + 舌红苔厚腻」。根因是标签体系里没有
`苔薄`/`苔白`/`舌淡红`，top-k 并集必然向高频标签塌陷。

本项目的做法：**按轴互斥分类**（轴内 softmax），逐维 mask 处理部分标注。

## 目录

```
src/schema.py        轴/原子定义、三套数据源的标签映射
src/data.py          数据源 → 统一样本表（带逐轴 mask）
src/model.py         ResNet50 + 4 个轴头 + 8 个二分类头
src/train.py         两阶段训练 + 验证 + 测试 + metrics.json
src/predict.py       单图推理，输出主仓 --tongue 能吃的原子
src/derive_caps.py   由实测指标派生 recognition_cap
src/check_data.py    放好数据后先跑这个，确认目录与标签被正确读取
DOWNLOAD.md          两个需登录数据集的下载清单（含放置路径）
out/<tag>/           model.pt / metrics.json / caps.json / train.log
```

## 环境

用主仓的 py310 解释器（已装 torch 2.10+cu128）：

```bash
PY=/d/workspace/env/miniconda3/envs/py310/python.exe
```

## 训练

```bash
cd /d/workspace/tongue-train/src

# 阶段一：百度集四轴（1901 张，全标注）
$PY train.py --sources baidu --tag baidu_v1 --stage1 8 --stage2 22

# 阶段二：并入 TMC-Tongue 后加舌形（需先下载，见下）
$PY train.py --sources baidu,tmc --tag v2 --stage1 8 --stage2 22
```

实测吞吐 176 图/秒、峰值显存 3.1 GB（RTX 4060 Laptop 8.6 GB）。
1901 张约 12 s/epoch，30 epoch 约 8–15 分钟。

## 评估口径

测试集按 `(来源, 舌色)` 分层留出 15%，打印：

- 轴：准确率、宏 F1、逐类召回、混淆矩阵
- 二分类：准确率、F1、正类数
- 每个指标都附 **多数类基线**（人工核对时才不会被准确率骗）

## 与主仓对接

```bash
$PY predict.py --image some.jpg --json
# → [{"atom_id":"L1-T002","name":"舌淡","confidence":0.91,"source":"tongue"}, ...]

# 默认只输出四轴（舌色/苔色/厚薄/腻否）。舌形跨源不稳，需要时显式开：
$PY predict.py --image some.jpg --json --with-shape
```

主仓直接：

```bash
uv run python main.py "胃脘隐痛，喜温喜按" --tongue L1-T002,L1-T013,L1-T016
```

`cap` 由 `derive_caps.py` 按实测指标派生，替换主仓里手写的 `recognition_cap`。

## 放好数据后先自检

```bash
cd /d/workspace/tongue-train/src
$PY check_data.py
```

它会打印每个来源的样本数、每种原子多少张、以及「可训性判断」——
只有正例没有负例的二分类头会被明确标出来。

## 数据来源

| 源 | 规模 | 覆盖 | 状态 |
|---|---|---|---|
| 百度 AI Studio 舌象集 | 1,901 张四轴完整 | 舌色 5 / 苔色 3 / 厚薄 / 腻否 + 齿痕539、剥苔132 | ✅ 已就位 |
| train4（队友旧数据集） | 5,762 张 | 舌形（裂纹/瘀点/瘀斑/齿痕） | ✅ 已就位，仅用于二分类头 |
| **TMC-Tongue** | 6,719 张，21 类 | **胖大舌、剥苔、光滑苔(滑)、红点舌(点刺)、紫舌** | ✅ 已就位（Kaggle 同名集） |
| TongueAtlas-4K | 4,000 张，22 类 ISO 四轴 | 全 22 类（含苔燥、舌绛） | ⬜ 需申请（CC BY） |

### TMC-Tongue（已就位，流程留档）

Dryad 已改成**必须登录**才能下载（匿名请求返回 401）：

1. 注册 <https://datadryad.org> 账号（免费）
2. 打开 <https://datadryad.org/dataset/doi:10.5061/dryad.1c59zw48r>
3. 下载 `shezhen_datasets1.zip`（2.34 GB），解压到 `data/tmc/`
4. 跑：`$PY train.py --sources baidu,tmc --tag v2`

`data.py::from_tmc` 会自动找 COCO json 并转成图像级标签（检测框是否出现 → 该原子有没有）。

### TongueAtlas-4K（可选，最全）

Zenodo 文件受限：登录后点 Request access，再下 `images.zip` + `labels.xlsx`。
21 项 ISO 四轴标签含 `moist`(滑)、`dry`(燥)、`enlarged`(胖大)、`spots`(点刺)，
是目前唯一能补齐"舌绛 / 苔燥"的公开集。

## 最新结果（v4，三源合并）

| 轴 | 准确率 | 基线 | 跨源一致性（baidu / TMC） |
|---|---|---|---|
| 舌色 | 0.733 | 0.619 | 0.693 / 0.779 |
| 苔色 | 0.877 | 0.701 | 0.813 / 0.897 |
| 厚薄 | 0.841 | 0.606 | 仅百度集有标注 |
| 腻否 | 0.788 | 0.717 | 仅百度集有标注 |

舌形头**不跨源**：裂纹在 train4 上 F1 0.917、在 TMC 上 0.685；齿痕 0.798 vs 0.547。
证型满覆盖 21/23（旧模型 13/23）。**结论：四轴可用，舌形只能当弱证据。**

## 当前已知限制

1. **齿痕/剥苔/裂纹/点刺的二分类头无法用百度集训练**：该集只标了正例，
   没标不等于没有。等 TMC 接入后才有负样本。
2. **无真实手机照片验证集**：现在两个都是图库数据，门诊/自拍照片的域偏移未知。
   收 50–100 张真实照片是上线前的硬要求。
3. 青紫舌 10 张、绛舌 34 张，训练集里过少，recall 会很低——不要因此调到低阈值。
4. **舌形轴不跨源**（裂纹 0.917→0.685），下一步应做舌体 ROI 裁剪统一尺度，
   而不是继续堆数据。
5. 苔滑 F1 0.262、胖大舌 0.409，目前 cap 置 0，不输出。

---

## 决策记录（训练过程中定的，非用户指定）

| 决策 | 理由 |
|---|---|
| 按轴 softmax，不用 kNN 并集 | 旧模型 top-3 近邻标签取并集，"任一命中" 99.7% 但集合全等只有 20.6%——并集本身在灌假阳性。轴内互斥（一个舌头只有一个底色）能直接消掉这类错误 |
| 不做色相抖动 | 舌色/苔色就是颜色判断，hue 抖动等于把标签搞乱。只保留极轻微亮度/对比度（0.08） |
| 图片预载入内存 | Windows 上 DataLoader 每轮 spawn 子进程，实测吞吐被压到 37 图/秒；预载后 128 图/秒 |
| train4 只用于舌形四个头 | 它的颜色/苔色标注不完整（只有"舌淡白 + 尖边红 + 复合标签"），强行用会把"没标"当"没有" |
| train4 只认 齿痕/裂纹/瘀点/瘀斑 | **v1 踩过坑**：剥苔/胖大/苔滑/点刺它根本没标，被当成负样本，剥苔 F1 掉到 0.49。v2 起这些维度全部置 None |
| 划分按 (来源, 舌色) 分层 | 单纯随机分会造成某个类在测试集里只有 1–2 张（v1 青紫 1 张、绛 5 张），指标毫无意义 |
| cap 按逐类召回派生，样本 < 20 封顶 0.5 | v1 里舌绛召回 0.00 却因轴 acc 0.696 被给了 0.5——轴整体还行不代表每个类都行 |
| 阈值默认 0.5，可按轴覆盖 | 宁可让模型弃权（不输出该原子），也不要给一个高置信的错误证据 |
