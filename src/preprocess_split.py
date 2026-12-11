"""
烟叶数据集预处理：解压 → 按图像哈希分组切分 → 生成 512² uint8 memmap 缓存
================================================================================
为什么必须分组切分：实测 data1 内部有 161 组 / 353 张近重复（10.1%），
随机按文件切会让同一片叶子的多拍版本同时进 train 和 test —— 静默数据泄漏。

用法：python precache_tobacco.py [--size 512]
输出：/root/autodl-tmp/cache/tobacco_<size>/{train,val,test}_{img,msk}.u8 + meta.json
      （格式与现有 riceg5932/plantseg 缓存完全一致，可直接给 train_unified.py 用）
"""
import argparse
import collections
import hashlib
import json
import os
import random
import time
import zipfile

import numpy as np
from PIL import Image

ZIP = "/root/autodl-tmp/tobacco_kaggle.zip"
RAW = "/root/autodl-tmp/data/tobacco"
CACHE = "/root/autodl-tmp/cache"

SUBSETS = [
    ("data1", "data1/data1/imgs", "data1/data1/masks"),
    ("data2", "data2/data/imgs", "data2/data/masks"),
]


def extract():
    if os.path.isdir(os.path.join(RAW, "data1")):
        print("[extract] 已存在，跳过", flush=True)
        return
    os.makedirs(RAW, exist_ok=True)
    t0 = time.time()
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(RAW)
    print("[extract] 完成 %.0fs -> %s" % (time.time() - t0, RAW), flush=True)


def collect():
    pairs = []
    for subset, d_img, d_msk in SUBSETS:
        ip = os.path.join(RAW, d_img)
        mp = os.path.join(RAW, d_msk)
        names = sorted(f for f in os.listdir(mp) if f.lower().endswith(".png"))
        for f in names:
            i = os.path.join(ip, f)
            if os.path.exists(i):
                pairs.append((i, os.path.join(mp, f), subset))
    print("[collect] 图像-掩码对 %d" % len(pairs), flush=True)
    return pairs


def ahash(path):
    """32x32 平均哈希，用来找近重复（同一片叶子多拍/增强）"""
    im = Image.open(path).convert("L").resize((32, 32), Image.BILINEAR)
    a = np.array(im, dtype=np.float32)
    return hashlib.md5((a > a.mean()).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    extract()
    pairs = collect()

    # ---- 分组：同一哈希 = 同一组，绝不跨 split ----
    t0 = time.time()
    groups = collections.OrderedDict()
    for i, (ip, mp, sub) in enumerate(pairs):
        groups.setdefault(ahash(ip), []).append(i)
        if (i + 1) % 500 == 0:
            print("  hash %d/%d %.0fs" % (i + 1, len(pairs), time.time() - t0), flush=True)
    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)
    n = len(keys)
    tr_k = keys[: int(n * .8)]
    va_k = keys[int(n * .8): int(n * .9)]
    te_k = keys[int(n * .9):]
    split_of = {}
    for name, ks in (("train", tr_k), ("val", va_k), ("test", te_k)):
        for k in ks:
            for idx in groups[k]:
                split_of[idx] = name
    print("[split] 组数 %d（组大小>1 的有 %d 组）" %
          (n, sum(1 for v in groups.values() if len(v) > 1)), flush=True)

    # ---- 写缓存 ----
    out = os.path.join(CACHE, "tobacco_%d" % args.size)
    os.makedirs(out, exist_ok=True)
    meta = dict(dataset="tobacco", size=args.size, splits={})

    for split in ("train", "val", "test"):
        items = [pairs[i] for i in range(len(pairs)) if split_of.get(i) == split]
        if not items:
            continue
        n_i = len(items)
        img_p = os.path.join(out, "%s_img.u8" % split)
        msk_p = os.path.join(out, "%s_msk.u8" % split)
        imgs = np.lib.format.open_memmap(img_p, mode="w+", dtype=np.uint8,
                                        shape=(n_i, args.size, args.size, 3))
        msks = np.lib.format.open_memmap(msk_p, mode="w+", dtype=np.uint8,
                                        shape=(n_i, args.size, args.size))
        bad = empty = 0
        t1 = time.time()
        for j, (ip, mp, _sub) in enumerate(items):
            try:
                imgs[j] = np.array(Image.open(ip).convert("RGB").resize(
                    (args.size, args.size), Image.BILINEAR), dtype=np.uint8)
                a = np.array(Image.open(mp).convert("L").resize(
                    (args.size, args.size), Image.NEAREST))
                m = (a > 0).astype(np.uint8)          # 原掩码是二值 0/1
                msks[j] = m
                if m.max() == 0:
                    empty += 1
            except Exception as e:
                bad += 1
                imgs[j] = 0
                msks[j] = 0
            if (j + 1) % 300 == 0:
                print("  %s %d/%d %.0fs" % (split, j + 1, n_i, time.time() - t1), flush=True)
        imgs.flush(); msks.flush()
        del imgs, msks
        meta["splits"][split] = dict(n=n_i, img=img_p, msk=msk_p, bad=bad, thresh=0,
                                     empty=empty)
        gb = (os.path.getsize(img_p) + os.path.getsize(msk_p)) / 2 ** 30
        print("%s: %d 张, %.2f GB, 坏图 %d, 空掩码 %d, %.0fs" %
              (split, n_i, gb, bad, empty, time.time() - t1), flush=True)

    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), ensure_ascii=False, indent=2)
    print("缓存完成 ->", out, flush=True)


if __name__ == "__main__":
    main()
