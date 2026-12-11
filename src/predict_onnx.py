# -*- coding: utf-8 -*-
"""最小可运行推理示例：用 ONNX Runtime 跑 LALE，输出病斑掩膜与占比。

用法：
  python src/predict_onnx.py --image examples/leaf_1.jpg --out out/mask.png

只用 onnxruntime + numpy + pillow，CPU 即可。
"""
import argparse
import os

import numpy as np
from PIL import Image

SIZE = 512
# ImageNet 归一化，0-255 尺度（等价于先 /255 再按 mean/std 归一化）
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def preprocess(path):
    im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32)
    x = (x - MEAN) / STD
    return im, x.transpose(2, 0, 1)[None]  # 1×3×512×512


def postprocess(im, logits, thresh=0.5):
    """logits: 1×2×512×512 -> 0/1 掩膜（类别 1 = 病斑）"""
    prob = 1.0 / (1.0 + np.exp(-(logits[0, 1] - logits[0, 0])))
    mask = (prob > thresh).astype(np.uint8)
    ratio = float(mask.mean())
    base = np.asarray(im, dtype=np.float32).copy()
    base[mask > 0] = base[mask > 0] * 0.45 + np.array([220, 40, 40]) * 0.55
    return mask, ratio, base.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="weights/tobacco.onnx")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="out/mask.png")
    ap.add_argument("--thresh", type=float, default=0.5)
    args = ap.parse_args()

    import onnxruntime as ort

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    im, x = preprocess(args.image)
    logits = sess.run(None, {name: x})[0]

    mask, ratio, overlay = postprocess(im, logits, args.thresh)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    Image.fromarray(overlay).save(args.out)
    raw = os.path.splitext(args.out)[0] + "_raw.png"
    Image.fromarray(mask * 255).save(raw)

    level = "轻度" if ratio < 0.05 else ("中度" if ratio < 0.15 else "重度")
    print("病斑像素占比 %.4f -> %s" % (ratio, level))
    print("叠加图:", args.out, "| 掩膜:", raw)


if __name__ == "__main__":
    main()
