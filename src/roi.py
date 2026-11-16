# -*- coding: utf-8 -*-
"""舌体 ROI：把舌头从整张脸里切出来，统一尺寸。

动机：手机竖拍 1800×4000 缩到 224，舌头只剩约 90×70 像素，齿痕这种
边缘细节直接被抹掉——实测齿痕召回 .595 → .280。"看得见边缘"是前提。

实现三种方法，用同一批样图对比后再定：
  center   中心裁切（基线，不用任何模型）
  color    HSV 舌色分割 + 最大连通域
  texture  局部方差（舌乳头纹理 vs 光滑皮肤）+ 最大连通域

输出统一为方图：bbox 外扩 margin 后按长边裁成正方形，再 resize。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def _largest_component(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """不依赖 scipy：用简单的行列投影 + BFS 找最大连通域。

    图不大（先缩到 160 宽处理），BFS 足够快。
    """
    from collections import deque

    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    best = None
    best_area = 0
    for y0 in range(0, h, 2):
        for x0 in range(0, w, 2):
            if not mask[y0, x0] or seen[y0, x0]:
                continue
            q = deque([(y0, x0)])
            seen[y0, x0] = True
            area = 0
            miny = maxy = y0
            minx = maxx = x0
            while q:
                y, x = q.popleft()
                area += 1
                miny, maxy = min(miny, y), max(maxy, y)
                minx, maxx = min(minx, x), max(maxx, x)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            if area > best_area:
                best_area = area
                best = (minx, miny, maxx, maxy)
    return best


def _bbox_center(img: Image.Image, side_ratio: float = 0.72,
                 cy_ratio: float = 0.52) -> tuple[int, int, int, int]:
    """先验框：舌头通常在画面中部偏下。检测失败时用它，而不是整图。"""
    w, h = img.size
    side = int(min(w, h) * side_ratio)
    cy = int(h * cy_ratio)
    x0 = max(0, (w - side) // 2)
    y0 = max(0, min(h - side, cy - side // 2)) if h >= side else 0
    return (x0, y0, x0 + side, y0 + side)


def _bbox_color(img: Image.Image) -> tuple[int, int, int, int] | None:
    """舌体偏红/粉，且比周围皮肤更饱和；嘴唇更红、牙齿更亮、口腔更暗。"""
    small = img.convert("RGB").resize((160, int(160 * img.size[1] / img.size[0]) or 1))
    a = np.asarray(small).astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    val = mx / 255.0
    # 红/粉：R 明显高于 G，且不过暗（口腔）不过亮（牙/高光）
    reddish = (r - g > 12) & (r - b > 8)
    mask = reddish & (sat > 0.18) & (sat < 0.72) & (val > 0.28) & (val < 0.97)
    big = _largest_component(mask)
    if big is None:
        return None
    sx = img.size[0] / small.size[0]
    sy = img.size[1] / small.size[1]
    return (int(big[0] * sx), int(big[1] * sy),
            int(big[2] * sx), int(big[3] * sy))


def _bbox_texture(img: Image.Image) -> tuple[int, int, int, int] | None:
    """舌乳头纹理 → 局部方差高；皮肤/嘴唇相对平滑。"""
    small = img.convert("L").resize((160, int(160 * img.size[1] / img.size[0]) or 1))
    arr = np.asarray(small).astype(np.float32)
    # 3x3 局部方差（用平方均值减均值平方，纯 numpy）
    k = 3
    pad = np.pad(arr, k // 2, mode="edge")
    acc = np.zeros_like(arr)
    acc2 = np.zeros_like(arr)
    for dy in range(k):
        for dx in range(k):
            win = pad[dy:dy + arr.shape[0], dx:dx + arr.shape[1]]
            acc += win
            acc2 += win * win
    n = k * k
    var = acc2 / n - (acc / n) ** 2
    var = np.asarray(Image.fromarray(np.clip(var, 0, 255).astype(np.uint8))
                     .filter(ImageFilter.GaussianBlur(2)))
    if var.max() <= 1:
        return None
    # 固定分位必然切出 28% 的像素，整图纹理均匀时框就退化成整图。
    # 改用 Otsu：前景/背景可分时才给阈值，否则判为失败（交给先验框）。
    hist, _ = np.histogram(var, bins=64, range=(0, max(8.0, float(var.max()))))
    total = hist.sum()
    if total == 0:
        return None
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(64))
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(denom > 1e-9,
                           (mu_t * omega - mu) ** 2 / np.maximum(denom, 1e-9),
                           0.0)
    k = int(np.argmax(sigma_b))
    thr = (k + 1) * max(8.0, float(var.max())) / 64
    mask = var >= max(thr, 4.0)
    big = _largest_component(mask)
    if big is None:
        return None
    sx = img.size[0] / small.size[0]
    sy = img.size[1] / small.size[1]
    box = (int(big[0] * sx), int(big[1] * sy),
           int(big[2] * sx), int(big[3] * sy))
    # 覆盖了几乎整图 → 等于没分割，判失败
    if max(box[2] - box[0], box[3] - box[1]) >= 0.85 * min(img.size):
        return None
    return box


_METHODS = {"center": _bbox_center, "color": _bbox_color, "texture": _bbox_texture}


def tongue_roi(img: Image.Image, method: str = "color",
               margin: float = 0.30, out_size: int = 224,
               min_side_ratio: float = 0.0) -> Image.Image:
    """返回方形的舌头区域图。分割失败时退回中心裁切。

    `min_side_ratio` 很关键：颜色/纹理分割容易只框住舌头的**一块**（白苔区域
    被当成背景、纹理只在高频处出现），裁太紧会把舌体边缘切掉——而齿痕恰恰
    要看边缘。所以给一个下限，宁可多带点背景。
    """
    img = img.convert("RGB")
    W, H = img.size
    box = _METHODS[method](img)
    if box is None:
        box = _bbox_center(img)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 16 or h < 16:
        x0, y0, x1, y1 = _bbox_center(img)
        w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # 外扩后若已接近整图，就等于「不裁」——特写图本来就该整图用，
    # 硬裁只会把舌体边缘切掉，而齿痕恰恰看边缘。
    side = max(w, h) * (1 + 2 * margin)
    side = max(side, min_side_ratio * min(W, H))
    side = min(side, min(W, H))
    half = side / 2
    # 平移而不是补黑边：保证裁框整体落在图内
    cx = min(max(cx, half), W - half)
    cy = min(max(cy, half), H - half)
    return img.crop((int(cx - half), int(cy - half),
                     int(cx + half), int(cy + half))).resize(
        (out_size, out_size), Image.BICUBIC)
