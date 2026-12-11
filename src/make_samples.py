#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
烟叶数据集「标注样例」配图
================================================================================
把 6 组（原图 / 掩码 / 叠加）拼成一张总览图，用于 PPT、论文数据章节、
或给标注人员做参考。

输入：交付/烟叶标注样例/s{1..6}.png 与 s{1..6}_mask.png
输出：交付/烟叶标注样例/烟叶标注样例_总览.png

用法：/d/ana/python tools/make_tobacco_samples.py
"""
import os
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "交付", "烟叶标注样例")
OUT = os.path.join(DIR, "烟叶标注样例_总览.png")
SUBSET = {1: "data1", 2: "data1", 3: "data1", 4: "data2", 5: "data2", 6: "data2"}
ROWS = ["原图", "标注掩码", "叠加（红=病斑）"]


def main():
    ids = [i for i in range(1, 7)
           if os.path.exists(os.path.join(DIR, "s%d.png" % i))]
    if not ids:
        sys.exit("没找到样例图，先跑下载步骤")

    fig, axes = plt.subplots(3, len(ids), figsize=(3.0 * len(ids), 9.2))
    if len(ids) == 1:
        axes = axes.reshape(3, 1)

    for c, i in enumerate(ids):
        img = Image.open(os.path.join(DIR, "s%d.png" % i)).convert("RGB")
        msk = np.array(Image.open(os.path.join(DIR, "s%d_mask.png" % i)).convert("L"))
        fg = (msk > 0).astype(np.float32)
        ratio = fg.mean() * 100

        axes[0, c].imshow(img)
        axes[0, c].set_title("s%d · %s · 前景 %.2f%%" % (i, SUBSET[i], ratio),
                             fontsize=11, pad=6)

        axes[1, c].imshow(msk, cmap="gray", vmin=0, vmax=max(1, msk.max()))

        over = np.array(img, dtype=np.float32)
        mask3 = np.repeat(fg[..., None], 3, axis=2)
        over = over * (1 - 0.45 * mask3) + np.array([230, 30, 30]) * (0.45 * mask3)
        axes[2, c].imshow(np.clip(over, 0, 255).astype(np.uint8))

        for r in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for s in axes[r, c].spines.values():
                s.set_color("#CCCCCC")

    for r, name in enumerate(ROWS):
        axes[r, 0].set_ylabel(name, fontsize=12, labelpad=10)

    fig.suptitle("烟叶病害分割数据集标注样例（Kaggle · MD-Unet, Sci. Rep. 2025）",
                 fontsize=14, y=0.985)
    fig.text(0.5, 0.012,
             "掩码为单通道二值 PNG，前景=1（病斑），背景=0；原图 800×800。"
             "前景占比中位数 0.63%（data1）/ 1.10%（data2），属极小目标分割。",
             ha="center", fontsize=9.5, color="#555555")
    fig.tight_layout(rect=[0.02, 0.03, 1, 0.96])
    fig.savefig(OUT, dpi=170, facecolor="white")
    print("写出", OUT)
    for i in ids:
        m = np.array(Image.open(os.path.join(DIR, "s%d_mask.png" % i)).convert("L"))
        print("s%d %s 前景 %.3f%%" % (i, SUBSET[i], (m > 0).mean() * 100))


if __name__ == "__main__":
    main()
