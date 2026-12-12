# LALE · 烟叶病斑分割（Lightweight Attention-boosted Leaf Encoder）

面向烟田作业机器人的**轻量化病斑分割模型**。给定一张烟叶图像，输出逐像素的「背景 / 病斑」二分类掩膜，供定点喷药与云端看板计算病斑占比。

> 第八届全球校园 AI 算法精英大赛 · 赛题四 参赛实现
> 模型规模 **1.57 M** 参数，Jetson Orin NX 上 FP16 TensorRT 端到端单帧约 **27 ms**。

## 结果

| 指标 | LALE |
|---|---|
| mIoU | **93.37 %** |
| 前景 IoU（病斑类） | **87.15 %** |
| 参数量 | 1.57 M |
| 输入 / 输出 | 512×512×3 → 512×512×2 (logits) |

![对比](docs/figures/miou_comparison.png)

基座为轻量分割骨干，叠加三个改进模块：**多尺度特征融合**、**注意力增强**、**边界优化**。

## 目录

```
src/
  preprocess_split.py   数据集解压 → 按图像哈希分组切分 → 512² uint8 memmap 缓存
  train.py              统一训练脚本（多数据集 / 多模型，同一套评测协议）
  export_onnx.py        导出固定 shape ONNX（含 torch2.0 unflatten symbolic 补丁）
  predict_onnx.py       最小可运行推理示例（ONNX Runtime，无需 PyTorch）
  make_samples.py       批量生成可视化样例图
deploy/
  jetson_tobacco_seg.py  Jetson + TensorRT FP16 实时推理（D435i 相机 / --test 自带样本）
weights/
  tobacco_lale_best.pth  PyTorch 权重
  tobacco.onnx           固定 1×3×512×512 输入，输出 1×2×512×512 logits
examples/
  leaf_1.jpg / leaf_1_mask.png   样例输入与人工标注（用于自测）
cloud/
  flexus/               华为云 Flexus ECS 看板：Flask + MySQL + Redis + Nginx + systemd
  ascend/               昇腾 310P 侧：pyACL 推理 + 443 反向轮询控制通道
docs/figures/            论文图表
```

## 快速开始（只推理，不需要 GPU）

```bash
pip install onnxruntime numpy pillow
python src/predict_onnx.py --image examples/leaf_1.jpg --out out/mask.png
```

输出 `out/mask.png`（红底病斑叠加）与 `out/mask_raw.png`（0/1 掩膜），并在终端打印病斑像素占比。阈值与严重度分级（<5% 轻度 / 5–15% 中度 / ≥15% 重度）与机载端一致。

## 训练

数据：两个公开烟叶病害分割子集（data1 / data2）。**必须按图像哈希分组切分**——实测 data1 内部有 161 组近重复（10.1 %），按文件随机切会让同一片叶子的多拍版本同时进 train 和 test。

```bash
# 1) 预处理（把路径常量改成你自己的数据目录）
python src/preprocess_split.py --size 512
# 2) 训练
python src/train.py --dataset tobacco --model lale --epochs 80 --size 512 --bs 8
```

脚本里的绝对路径（`/root/autodl-tmp/...`）与监控依赖（`train_monitor`）是比赛期间的原始形态，迁到自己的环境时按注释替换即可，训练逻辑本身不依赖它们。

## 导出与部署

```bash
python src/export_onnx.py --model lale --ckpt weights/tobacco_lale_best.pth --out weights/tobacco.onnx --size 512
```

Jetson 端用 `trtexec` 转 FP16 engine，再跑 `deploy/jetson_tobacco_seg.py`（需 `tensorrt`、`pycuda`、`cv2`）。

## 云端与昇腾部署（华为云）

模型之外的整套云端代码在 [`cloud/`](cloud/)：CodeArts 代码智能体生成的 Flask 看板、10 步一键部署脚本，以及「Flexus ECS ⇄ 内网昇腾 310P」的 443 反向轮询通道。

- **云端**：Ubuntu 24.04 / 2 核 4G，`cloud/flexus/deploy.sh` 幂等部署（MySQL 256M、Redis LRU、2G swap、nginx 8080 反代、systemd 自启），公网 8080 可访问、重启自恢复
- **昇腾**：`atc` 把 ONNX 转 om（约 4.6 MB），pyACL 单帧 **3.11 ms**（含前后处理；纯 NPU 1.676 ms），比云端 CPU（66~82 ms）快 21~26 倍、比 Jetson 端侧（27 ms）快约 9 倍
- **安全**：仓库不含任何真实口令、token、公网 IP，全部走环境变量

部署步骤、接口表与实测数据见 [cloud/README.md](cloud/README.md)。

## 数据与隐私

仓库**不含训练数据**，只提供样例图与权重。数据集请从各子集原始发布页获取并遵守其许可。

## License

MIT（见 `LICENSE`）。模型权重同样以 MIT 发布，仅供研究与竞赛复现；田间使用请自行评估风险。
