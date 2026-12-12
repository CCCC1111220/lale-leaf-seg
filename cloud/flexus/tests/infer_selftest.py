# -*- coding: utf-8 -*-
"""infer.py 自测：用一张标注样例跑推理，对比真值。"""
import numpy as np
from PIL import Image

import infer

img = Image.open("/opt/leafbot/sample_s1.png")
mask, ratio, ms = infer.predict(img)
print("ratio=%.4f  infer_ms=%.1f  mask_sum=%d  shape=%s" % (ratio, ms, int(mask.sum()), mask.shape))

ov = infer.overlay(img, mask)
ov.save("/opt/leafbot/static/uploads/mask/selftest_overlay.png")
print("overlay saved")

gt = np.asarray(
    Image.open("/opt/leafbot/sample_s1_mask.png").convert("L").resize(
        (mask.shape[1], mask.shape[0]), Image.NEAREST
    )
) > 0
p = mask.astype(bool)
inter = int((p & gt).sum())
union = int((p | gt).sum())
iou = 100.0 * inter / union if union else None
print("gt_ratio=%.4f  pred_ratio=%.4f  IoU_vs_gt=%s" % (gt.mean(), p.mean(), iou))
print("INFER_SELFTEST_DONE")