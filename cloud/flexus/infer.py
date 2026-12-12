# -*- coding: utf-8 -*-
"""ONNX 推理封装（tobacco.onnx / LALE）。

模型规格（已实测）：
    输入  input  [1, 3, 512, 512]   float32，ImageNet 归一化（0-255 尺度）
    输出  logits [1, 2, 512, 512]   背景/病斑双通道 logits
二值化：argmax(logit1 > logit0)，等价 sigmoid(logit1 - logit0) > 0.5。
模型在模块级只加载一次（不在每次请求时 load）。
"""
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

from config import config

# ---- 模块级：只初始化一次 ----
_sess = None
_MEAN = np.array(config.NORM_MEAN, dtype=np.float32).reshape(1, 1, 3)
_STD = np.array(config.NORM_STD, dtype=np.float32).reshape(1, 1, 3)


def get_session():
    """懒加载 onnxruntime 会话（线程数与 2 核机器匹配）。"""
    global _sess
    if _sess is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = config.ORT_INTRA_THREADS
        so.inter_op_num_threads = config.ORT_INTER_THREADS
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _sess = ort.InferenceSession(
            config.MODEL_PATH, sess_options=so, providers=["CPUExecutionProvider"]
        )
    return _sess


def preprocess(pil_img, size=None):
    """PIL 图 -> NCHW float32，ImageNet 归一化。"""
    size = size or config.MODEL_INPUT_SIZE
    img = pil_img.convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32)          # HWC, 0-255
    x = (x - _MEAN) / _STD
    x = x.transpose(2, 0, 1)[None, ...]            # NCHW
    return np.ascontiguousarray(x)


def predict(pil_img):
    """推理一张图。

    返回 (mask, ratio, infer_ms)：
        mask     uint8 ndarray，尺寸 = 模型输入尺寸(512x512)，取值 {0,1}
        ratio    病斑像素占整图比例（0~1）
        infer_ms 纯推理耗时（毫秒）
    """
    sess = get_session()
    x = preprocess(pil_img)
    in_name = sess.get_inputs()[0].name
    t0 = time.time()
    logits = sess.run(None, {in_name: x})[0][0]     # [2, H, W]
    infer_ms = (time.time() - t0) * 1000.0
    mask = (logits[1] > logits[0]).astype(np.uint8)
    ratio = float(mask.mean())
    return mask, ratio, infer_ms


def foreground_prob(pil_img):
    """返回前景（病斑）概率图，便于前端调阈值/可视化。形状 = 模型输入尺寸。"""
    sess = get_session()
    x = preprocess(pil_img)
    in_name = sess.get_inputs()[0].name
    logits = sess.run(None, {in_name: x})[0][0]     # [2, H, W]
    diff = logits[1] - logits[0]
    return (1.0 / (1.0 + np.exp(-diff))).astype(np.float32)


def overlay(pil_img, mask, color=(255, 0, 0), alpha=0.45):
    """把 mask 以半透明颜色叠加到原图，返回 PIL Image（尺寸=模型输入尺寸）。"""
    size = config.MODEL_INPUT_SIZE
    base = np.asarray(
        pil_img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32
    )
    tint = np.zeros_like(base)
    tint[..., 0], tint[..., 1], tint[..., 2] = color
    m = mask.astype(bool)
    out = base.copy()
    out[m] = base[m] * (1 - alpha) + tint[m] * alpha
    return Image.fromarray(out.astype(np.uint8))