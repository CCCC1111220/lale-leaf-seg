#!/bin/bash
# onnx → om（CANN 9.1 / Ascend 310P3）；在昇腾容器内执行
# 用法：bash atc_convert.sh [onnx 路径] [输出前缀]
set -e
ONNX="${1:-/workspace/tobacco.onnx}"
OUT="${2:-/workspace/tobacco_310p}"

atc --model="$ONNX" \
    --framework=5 \
    --output="$OUT" \
    --input_format=NCHW \
    --input_shape="input:1,3,512,512" \
    --soc_version=Ascend310P3 \
    --log=error

ls -lh "$OUT.om"
echo "转换完成：$OUT.om（约 4.6 MB），单帧推理见 infer_310p.py"
