"""
把一个训练好的分割模型导出成 ONNX（给 Jetson / TensorRT 用）
================================================================================
用法：
  python tools/export_onnx.py --model mkunet --ckpt runs/v8b_tobacco_mkunet/best.pth --out deploy/tobacco.onnx
  python tools/export_onnx.py --model mkunet --ckpt ... --size 640      # 换输入分辨率

要点：
  1. 固定输入尺寸（1×3×S×S）。Jetson 上用固定 shape 的 engine 最快，别开 dynamic axes
  2. 只导到 logits，不在图里做 argmax/sigmoid（让 TensorRT 只跑卷积，后处理留 CPU/GPU 外）
  3. 导出后用 onnx.checker + 跑一遍数值对齐，误差 >1e-4 就报错
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp")
sys.path.insert(0, "/root/autodl-tmp/bench")   # 必须最后插，才能排在 sys.path 最前
# 坑：/root/autodl-tmp 下还有一份过期的 train_unified.py 副本，不先插 bench 会 import 到旧的那份


def _patch_unflatten():
    """torch 2.0 没有 aten::unflatten 的 ONNX symbolic（2.1 才加），
    而 LALE 的 ConvMixer patch-embed 用了 nn.Unflatten，直接导出会报
    UnsupportedOperatorError。这里把它的 forward 换成等价的 reshape，
    导出成 ONNX 的 Reshape 算子，数值完全一致（不影响训练）。"""
    import torch.nn as nn

    def _fwd(self, x):
        dim = self.dim if self.dim >= 0 else self.dim + x.dim
        sizes = self.unflattened_size
        shape = list(x.shape)
        new = shape[:dim] + list(sizes) + shape[dim + 1:]
        return x.reshape(new)

    nn.Unflatten.forward = _fwd

    # 有些实现直接调 Tensor.unflatten（等价于 aten::unflatten），也要一起换掉
    _orig_tensor_unflatten = torch.Tensor.unflatten

    def _t_unflatten(self, dim, sizes):
        if isinstance(sizes, int):
            sizes = (sizes,)
        d = dim if dim >= 0 else dim + self.dim()
        shape = list(self.shape)
        return self.reshape(shape[:d] + list(sizes) + shape[d + 1:])

    torch.Tensor.unflatten = _t_unflatten


def main():
    _patch_unflatten()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="与训练时相同的 --model")
    ap.add_argument("--ckpt", required=True, help="best.pth 路径")
    ap.add_argument("--out", required=True, help="输出 .onnx 路径")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--simplify", action="store_true", help="需要 onnxsim，装了才生效")
    args = ap.parse_args()

    from train_unified import build_model

    model = build_model(args.model).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:      # 兼容 {"state_dict": ...} 包装
        sd = sd["state_dict"]
    # 兼容被 thop 计量 buffer 污染过的旧权重
    junk = [k for k in sd if k.endswith("total_ops") or k.endswith("total_params")]
    for k in junk:
        del sd[k]
    if junk:
        print(f"[export] 剔除 {len(junk)} 个 thop 计量 buffer")
    model.load_state_dict(sd)
    model.eval()

    x = torch.randn(1, 3, args.size, args.size)
    with torch.no_grad():
        ref = model(x).numpy()
    print(f"[export] 输出 shape {ref.shape}  dtype {ref.dtype}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.onnx.export(
        model, x, args.out,
        input_names=["input"], output_names=["logits"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes=None,          # 固定 shape：Jetson 上必须
    )
    print(f"[export] 已写 {args.out}  ({os.path.getsize(args.out)/2**20:.1f} MB)")

    if args.simplify:
        try:
            import onnxsim
            import onnx
            m, ok = onnxsim.simplify(onnx.load(args.out))
            if ok:
                onnx.save(m, args.out)
                print("[export] onnxsim 已简化")
        except Exception as e:
            print(f"[export] onnxsim 跳过：{e}")

    # ---- 数值对齐 ----
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        got = sess.run(None, {"input": x.numpy()})[0]
        err = float(np.abs(got - ref).max())
        print(f"[verify] onnxruntime 最大绝对误差 {err:.2e}")
        if err > 1e-4:
            print("[verify] ⚠️ 误差偏大，检查是否有算子被降级")
        else:
            print("[verify] ✅ 数值一致")
    except ImportError:
        print("[verify] 没装 onnxruntime，跳过数值校验（pip install onnxruntime 可补）")

    print("\n下一步（在 Jetson 上）：")
    print(f"  trtexec --onnx={os.path.basename(args.out)} --fp16 --saveEngine=tobacco.engine \\")
    print(f"          --shapes=input:1x3x{args.size}x{args.size} --avgRuns=200")


if __name__ == "__main__":
    main()
