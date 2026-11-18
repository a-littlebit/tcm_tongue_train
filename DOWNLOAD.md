# 数据下载清单

两个需要登录的数据集。下载完放进指定目录，跑 `python src/check_data.py` 就能确认是否被正确读取。

---

## 1. TMC-Tongue（优先，补 `苔滑` / `胖大舌` / `苔剥落`）

**状态：已通过 Kaggle 同名数据集获取**（`data/shezhen_datasets1.zip`，2.2 GB）。
Dryad 网页在浏览器里也报错，匿名 API 返回 401 / 403，实际走 Kaggle 更省事。
以下流程保留作记录。

1. 注册 <https://datadryad.org>（免费，邮箱验证即可）
2. 打开数据集页：<https://datadryad.org/dataset/doi:10.5061/dryad.1c59zw48r>
3. 下载唯一的数据文件：`shezhen_datasets1.zip`，**2.34 GB**
4. 放到：`D:\workspace\src\tongue-train\data\tmc\`
5. 解压（保持原有层级，不要打平）：

```
D:\workspace\src\tongue-train\data\tmc\
  shezhenv3 coco\      ← 训练/验证/测试 + annotations
  shezhenv3 txt\
  shezhenv3 xml\
  README.md
```

6. 校验：

```bash
cd /d/workspace/tongue-train/src
/d/workspace/env/miniconda3/envs/py310/python.exe check_data.py
```

看到 `[TMC 原始扫描]` 里 `images 5594 / annotations ...` 就对了，
`[TMC-Tongue]` 段应出现 `胖大舌`、`苔滑`、`苔剥落` 的正例计数。

**用下载工具**：Dryad 的下载链接带会话，aria2/IDM 需要先在浏览器登录后复制
真实下载地址（或导出 cookie）。如果嫌麻烦，浏览器直接下 2.34 GB 通常也能到
几 MB/s，十分钟量级。

---

## 2. TongueAtlas-4K（可选，补 `舌绛` / `苔燥` / 更全的舌形）

这两个原子当前**没有任何证型引用**，所以优先级低于 TMC。想要更完整的 22 类
标注体系再下。

1. 注册/登录 <https://zenodo.org>
2. 打开 <https://zenodo.org/records/17557646>
3. 点 **Request access**（作者审核，通常较快；CC BY 许可）
4. 通过后下载：`images.zip`（4,000 张）+ `labels.xlsx`（22 类标签）
5. 放到：

```
D:\workspace\src\tongue-train\data\tongueatlas\
  images\
  labels.xlsx
```

6. 告知我一声，我会加一个 `from_tongueatlas()` 解析器（`labels.xlsx` 的列格式
   需要看到真实文件才能确定，`check_data.py` 会先把表头打出来）。

---

## 3. 真实手机照片（比上面两个都重要）

现在所有数据都来自图库（百度 AI Studio + 队友收集），**门诊/自拍场景的域偏移
完全未知**。之前实测旧模型跨源舌色准确率 15.6%，就是域偏移的演示。

上线前需要 50–100 张真实照片，要求：

- 手机后置摄像头，自然光或室内白光，不逆光、不用美颜/滤镜
- 舌头自然伸出，能看到舌面（不用拍舌下）
- 尽量覆盖：淡红 / 淡白 / 红 / 黄苔 / 白苔 / 厚苔 / 薄苔各若干
- 放 `data/real/`，可以不标注——我会先用模型跑一遍看分布是否合理，
  再挑一批人工核对

这批数据的作用不是训练，是**验收**：训练集上 90%、真实照片上 60% 的模型
是不能上线的，而这件事只有这批照片能测出来。
