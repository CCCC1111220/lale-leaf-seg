#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
烟叶病斑实时分割（替换原来的 115 类 SegNext 模型）
================================================================================
模型：LALE 基线（前景 IoU 87.15），输入 1x3x512x512，输出 1x2x512x512（背景/病斑）
引擎：tobacco_fp16.engine（TensorRT 10.7，FP16，实测 5.83 ms / 171 FPS）

用法：
  python3 tobacco_seg.py --test      # 用自带 6 张样本验证精度（不需要相机）
  python3 tobacco_seg.py             # D435i 实时

归一化：和原脚本完全一致（MEAN/STD 是 0-255 尺度，等价于 x/255 后再按 ImageNet 归一化）
"""
import argparse
import os
import time

import cv2
import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda
import tensorrt as trt

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_PATH = os.path.join(HERE, "tobacco_fp16.engine")
SIZE = (512, 512)
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)
# 病斑面积占比 -> 严重度（按经验分档，比赛时可调）
SEVERITY = [(5.0, "轻度", (0, 200, 0)), (15.0, "中度", (0, 180, 255)), (1e9, "重度", (0, 0, 255))]


def load_engine(path):
    logger = trt.Logger(trt.Logger.WARNING)
    with open(path, "rb") as f:
        runtime = trt.Runtime(logger)
        return runtime.deserialize_cuda_engine(f.read())


class Seg:
    def __init__(self, engine_path=ENGINE_PATH):
        self.engine = load_engine(engine_path)
        self.ctx = self.engine.create_execution_context()
        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        self.out_shape = tuple(self.engine.get_tensor_shape(self.out_name))
        self.d_in = cuda.mem_alloc(1 * 3 * SIZE[0] * SIZE[1] * 4)
        self.d_out = cuda.mem_alloc(int(np.prod(self.out_shape)) * 4)
        self.stream = cuda.Stream()
        self.out_host = np.empty(self.out_shape, dtype=np.float32)

    def infer_roi(self, bgr, gate, margin=0.08):
        """先按门控框出叶片，裁剪后缩放到 512 再推理，最后把结果贴回全图。
        为什么必须这样做：训练时叶片占满 800x800，病斑有几百像素；
        现场相机里叶片只占画面 36%，缩到 512 后病斑只剩几十像素，模型会漏掉。"""
        ys, xs = np.where(gate)
        if len(xs) < 50:
            return None, None, None
        H, W = gate.shape[:2]
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        mx = int((x1 - x0) * margin) + 4
        my = int((y1 - y0) * margin) + 4
        x0, x1 = max(0, x0 - mx), min(W, x1 + mx)
        y0, y1 = max(0, y0 - my), min(H, y1 + my)
        crop = bgr[y0:y1, x0:x1]
        # 补成正方形再缩放，避免长宽比被拉伸（训练集是正方形叶片）
        h, w = crop.shape[:2]
        side = max(h, w)
        square = np.zeros((side, side, 3), dtype=np.uint8)
        square[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
        pred_small, prob = self.infer(square)
        # 去掉补边区域的预测（补边是黑的，不该有病斑），再还原到原尺寸
        pred_small = pred_small.copy()
        if h != side or w != side:
            pred_small[:, :(side - w) // 2] = 0
            pred_small[:, (side - w) // 2 + w:] = 0
            pred_small[:(side - h) // 2, :] = 0
            pred_small[(side - h) // 2 + h:, :] = 0
        full = np.zeros((H, W), dtype=np.uint8)
        rs = cv2.resize(pred_small, (w, h), interpolation=cv2.INTER_NEAREST)
        full[y0:y1, x0:x1] = rs
        # 叶片区内的最大病斑概率：如果它很低（<0.2），说明模型确实"没看出病斑"，
        # 是域偏移而不是阈值问题；如果它 0.4~0.5，那就是阈值卡太死
        inner = prob.copy()
        if h != side or w != side:
            inner[:, :(side - w) // 2] = 0
            inner[:, (side - w) // 2 + w:] = 0
            inner[:(side - h) // 2, :] = 0
            inner[(side - h) // 2 + h:, :] = 0
        pmax = float(inner.max()) if inner.size else 0.0
        return full, prob, (x0, y0, x1, y1, pmax)

    def infer(self, bgr):
        """BGR uint8 (任意尺寸) -> (mask uint8 0/1, 前景概率图 float32)，均为 512x512"""
        x = cv2.resize(bgr, SIZE, interpolation=cv2.INTER_LINEAR)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32)
        x -= MEAN
        x /= STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...])
        cuda.memcpy_htod(self.d_in, x)
        self.ctx.set_tensor_address(self.in_name, int(self.d_in))
        self.ctx.set_tensor_address(self.out_name, int(self.d_out))
        self.ctx.execute_async_v3(stream_handle=self.stream.handle)
        self.stream.synchronize()
        cuda.memcpy_dtoh(self.out_host, self.d_out)
        # 二分类 argmax 等价于「logit1 > logit0」，不需要 softmax —— exp/sum 在 512² 上
        # 是纯 CPU 开销，实测能省下 10+ ms。prob 只用于显示，按需再算。
        out = self.out_host[0]                       # (2,512,512) logits
        mask = (out[1] > out[0]).astype(np.uint8)
        prob = 1.0 / (1.0 + np.exp(-(out[1] - out[0])))
        return mask, prob


def run_test():
    seg = Seg()
    print("engine 加载成功 | 输入 %s 输出 %s" % (seg.in_name, seg.out_shape))
    rows = []
    for i in range(12):
        ip, mp = os.path.join(HERE, "img_%d.png" % i), os.path.join(HERE, "msk_%d.png" % i)
        if not os.path.exists(ip):
            break
        bgr = cv2.imread(ip)
        gt = (cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        t0 = time.time()
        pred, prob = seg.infer(bgr)
        dt = (time.time() - t0) * 1000
        p, g = pred.astype(bool), gt.astype(bool)
        inter = (p & g).sum()
        union = (p | g).sum()
        iou = 100.0 * inter / union if union > 0 else (100.0 if not p.any() else 0.0)
        gt_r, pr_r = 100 * g.mean(), 100 * p.mean()
        rows.append((i, gt_r, pr_r, iou, dt))
        print("  #%d 真值%6.2f%%  预测%6.2f%%  前景IoU %5.2f%%  %5.1f ms" %
              (i, gt_r, pr_r, iou, dt))
    if rows:
        valid = [r[3] for r in rows]
        print("\n  平均前景 IoU = %.2f%%   （训练时测试集整体为 87.15%%）" % np.mean(valid))
        print("  平均单帧 %.1f ms  ≈ %.0f FPS" % (np.mean([r[4] for r in rows]),
                                              1000.0 / np.mean([r[4] for r in rows])))


def _find_cn_font():
    for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
              "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"):
        if os.path.exists(f):
            return f
    return None


_CN_FONT = _find_cn_font()


def put_cn(img, text, xy=(10, 10), size=26, color=(0, 200, 255)):
    """在 BGR 图上画中文（cv2.putText 只支持 ASCII，中文会变成 ?）"""
    from PIL import Image, ImageDraw, ImageFont
    if _CN_FONT is None:
        cv2.putText(img, text.encode("ascii", "replace").decode(), xy,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    font = ImageFont.truetype(_CN_FONT, size)
    d.text(xy, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def leaf_gate(frame):
    """用颜色找叶片区域，作为分割的有效区。
    动机：模型只见过「800x800 单片叶子特写」，没见过手和桌子，会大面积误检。
    先框出叶子，只在叶子上报病斑 —— 画面里没叶子就不报警。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 只取绿色叶面。病斑是褐色的，但它一定长在叶片内部 ——
    # 后面用「凸包 + 膨胀」把病斑包回来，比把棕色也塞进门控安全得多
    # （棕色范围会把皮肤、木桌一起吃进来，那正是之前满屏红的原因）
    m = cv2.inRange(hsv, (25, 45, 40), (95, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    # 只保留最大连通域，去掉零散背景
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros_like(m)
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    keep = (lab == idx).astype(np.uint8) * 255
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    # 凸包 + 按叶片尺寸成比例外扩。
    # 为什么不能用固定像素：叶片边上的大片病斑本身不是绿色，凸包会沿绿色点连线，
    # 从病斑内侧切过去 —— 表现就是"边角总缺一块"。外扩量必须跟叶片大小挂钩。
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        big = max(cnts, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(big)
        pad = max(14, int(0.09 * min(bw, bh)))     # 叶片短边的 9%（16% 会外扩到背景里）
        hull = cv2.convexHull(big)
        keep = np.zeros_like(keep)
        cv2.drawContours(keep, [hull], -1, 255, -1)
        # 先粗外扩（够到边角病斑），再重新取一次凸包让轮廓贴合
        keep = cv2.dilate(keep, np.ones((pad, pad), np.uint8))
        c2, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if c2:
            hull2 = cv2.convexHull(max(c2, key=cv2.contourArea))
            keep = np.zeros_like(keep)
            cv2.drawContours(keep, [hull2], -1, 255, -1)
        # 但不许超出画面边缘太多：夹回图像范围内（drawContours 已自动裁剪）
    return keep


def depth_gate(depth_m, color_shape, near_window=0.25):
    """用深度找最近的那一层物体（叶片），比颜色门控可靠得多：
    手和桌子要么更远、要么只是背景，深度一卡就掉。D435i 工作距离 >30cm 时深度有效。"""
    if depth_m is None:
        return None
    d = depth_m.astype(np.float32) / 1000.0          # mm -> m
    valid = (d > 0.15) & (d < 1.5)
    if valid.sum() < 1000:
        return None
    dmin = np.percentile(d[valid], 5)                # 最近表面的分位数，抗单点噪声
    m = ((d > dmin - 0.05) & (d < dmin + near_window)) & valid
    m = (m.astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    m = ((lab == idx).astype(np.uint8)) * 255
    if m.shape[:2] != color_shape[:2]:
        m = cv2.resize(m, (color_shape[1], color_shape[0]), interpolation=cv2.INTER_NEAREST)
    return m


def clean_mask(pred, min_area=200):
    """去掉噪点小连通域，再做一次闭运算补洞"""
    p = cv2.morphologyEx(pred, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(p, 8)
    out = np.zeros_like(p)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 1
    return out


def run_camera():
    import pyrealsense2 as rs
    seg = Seg()
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipeline.start(cfg)
    align = rs.align(rs.stream.color)      # 深度对齐到彩色，D435i 支持
    print("摄像头已开（彩色+深度） | q 退出 | s 存调试图")
    gate_mode = "深度+颜色" 
    n, t0 = 0, time.time()
    seg_big = np.zeros((480, 640), dtype=np.uint8)
    pmax = 0.0
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        c = frames.get_color_frame()
        if not c:
            continue
        frame = np.asanyarray(c.get_data())
        dframe = frames.get_depth_frame()
        depth_m = np.asanyarray(dframe.get_data()) if dframe else None
        # 门控每帧只算一次。深度优先（手表桌子的深度和叶片不同），拿不到深度再退回颜色
        gc = leaf_gate(frame)
        if (gc > 127).mean() > 0.06:          # 颜色找到了像样的叶片
            gate_big = gc > 127
            gate_mode = "颜色"
        else:                                  # 颜色没找到，才试深度
            gd = depth_gate(depth_m, frame.shape)
            if gd is not None:
                gate_big = gd > 127
                gate_mode = "深度"
            else:
                gate_big = gc > 127
                gate_mode = "无"
        if n % 2 == 0:
            full_pred, prob, roi = seg.infer_roi(frame, gate_big)
            if full_pred is None:
                seg_big = np.zeros(frame.shape[:2], dtype=np.uint8)
                pmax = 0.0
            else:
                seg_big = clean_mask(full_pred & gate_big.astype(np.uint8))
                pmax = roi[4]
        n += 1
        big = seg_big
        leaf_ratio = 100.0 * gate_big.mean()
        ratio = 100.0 * big.mean()
        # 病灶占比按「叶片内部」算，不是按整幅画面 —— 否则叶子小的时候严重度会被低估
        ratio_in_leaf = 100.0 * big.sum() / max(1, gate_big.sum())
        vis = frame.copy()
        red = np.zeros_like(frame)
        red[..., 2] = 255
        m = big > 0
        if m.any():
            vis[m] = (vis[m] * 0.55 + red[m] * 0.45).astype(np.uint8)
        if leaf_ratio < 2.0:
            lvl, col, txt = "未检测到叶片", (128, 128, 128), "no leaf"
        else:
            lvl, col = next((s, c2) for lim, s, c2 in SEVERITY if ratio_in_leaf < lim)
            txt = "lesion %.2f%%  %s" % (ratio_in_leaf, lvl)
        vis = put_cn(vis, txt, (10, 8), 28, col)
        # 画出叶片有效区轮廓，方便你确认门控对不对
        cnts, _ = cv2.findContours(gate_big.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        fps = n / max(1e-6, time.time() - t0)
        vis = put_cn(vis, "%.1f FPS  门控=%s  叶片%.1f%%  最大病斑概率%.2f" %
                     (fps, gate_mode, leaf_ratio, pmax), (10, 44), 22, (0, 255, 0))
        cv2.imshow("tobacco lesion", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):      # 存一张调试图（原图 + 叠加 + 门控），方便回传排查
            cv2.imwrite("debug_frame.jpg", frame)
            cv2.imwrite("debug_vis.jpg", vis)
            cv2.imwrite("debug_gate.png", gate_big.astype(np.uint8) * 255)
            print("已存 debug_frame.jpg / debug_vis.jpg / debug_gate.png")
    pipeline.stop()
    cv2.destroyAllWindows()
    print("平均端到端 %.1f FPS" % (n / max(1e-6, time.time() - t0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="用自带样本验证精度，不开相机")
    a = ap.parse_args()
    run_test() if a.test else run_camera()
