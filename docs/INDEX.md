# 文档索引

## 当前文档

| 文档 | 说明 |
|---|---|
| [README.md](../README.md) | 项目入口：训练/评估命令、数据来源、结果摘要与资产获取 |
| [DOWNLOAD.md](../DOWNLOAD.md) | 需登录数据集的下载清单与放置路径 |
| [NIGHT_PLAN.md](../NIGHT_PLAN.md) | 夜间分辨率实验计划（2026-11-17） |
| [NOTICE.md](../NOTICE.md) | 数据来源与许可（TongueDx 为 CC-BY-NC-SA） |
| [docs/INDEX.md](INDEX.md) | 本文档：当前文档清单、资产获取与项目关系 |

`data/` 下的数据集说明、`out/` 下的生成报告不纳入索引（均不进版本管理，本次未改动）。

## 资产获取

网盘链接见工作区根目录 `ASSET_LINKS.md`，链接待回填。对应包 `tongue_train_assets_2026-11-30.zip`，解压到 `tongue-train/` 根目录以还原 `data/`、`out/` 相对路径。

## 与其他项目的关系

本项目是舌象模型的训练仓，产出权重供 `tcm_backend/tongue` 推理服务加载。
