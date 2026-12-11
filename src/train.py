"""
统一训练脚本：4 个水稻数据集 × 多个模型，同一套协议
=====================================================
用法：
  python train_unified.py --dataset riceg5932 --model hmoe --epochs 80 --size 512 --bs 8
  python train_unified.py --dataset kaggle450 --model mamba_vision_T --epochs 80 --size 512 --bs 8
  python train_unified.py --dataset roboflow --model hmoe --epochs 80 --size 512 --bs 8
  python train_unified.py --dataset plantseg --model hmoe --epochs 56 --size 512 --bs 16

数据集：riceg5932 / kaggle450 / roboflow / plantseg
模型：hmoe / mamba_vision_T / mamba_vision_B
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train_monitor import TrainMonitor, MonitorConfig

DATA = "/root/autodl-tmp/data"
CLS = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
LESION = {"b150": 3, "bb150": 4, "bs150": 2}
SUBSET_TEST = {}
args_seed = [42]      # 供 build_items 使用（划分固定，不随训练种子变）；例如 {"rice": [(img, msk), ...]}，用于额外汇报作物子集指标

# 每个数据集的统一 epoch（14 个模型全部用同一个值，保证可比）
# 依据：PlantSeg 原文 40k iter / (11458/16≈716 it per epoch) ≈ 56 epoch
#      RiceSeg-5932 与 Kaggle450 均为新数据集，无公认值，按小数据集惯例取 80
EPOCHS = {"plantseg": 56, "riceg5932": 80, "kaggle450": 80, "roboflow": 80}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------- 数据 ----------------
def load_pair(img_path, mask_path, size, thresh=60):
    im = Image.open(img_path).convert("RGB").resize((size, size), Image.BILINEAR)
    mk = Image.open(mask_path).resize((size, size), Image.NEAREST)
    mk = np.array(mk)
    if mk.ndim == 3:
        mk = mk[..., 0]
    m = (mk > thresh).astype(np.float32)
    a = (np.array(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1)), torch.from_numpy(m)[None]


class SegDS(Dataset):
    def __init__(self, items, size, thresh=60, aug=False):
        self.items, self.size, self.thresh, self.aug = items, size, thresh, aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        x, y = load_pair(ip, mp, self.size, self.thresh)
        if self.aug and random.random() < 0.5:
            x = torch.flip(x, dims=[2])
            y = torch.flip(y, dims=[2])
        return x, y


class CacheDS(Dataset):
    """从 memmap 读，零解码零 resize"""
    def __init__(self, img_path, msk_path, size, aug=False):
        self.img = np.load(img_path, mmap_mode="r")
        self.msk = np.load(msk_path, mmap_mode="r")
        self.size, self.aug = size, aug

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        a = np.asarray(self.img[i], dtype=np.float32) / 255.0
        a = (a - MEAN) / STD
        m = np.asarray(self.msk[i], dtype=np.float32)[None]
        if self.aug and random.random() < 0.5:
            a = a[:, ::-1].copy()
            m = m[:, :, ::-1].copy()
        return torch.from_numpy(a.transpose(2, 0, 1)), torch.from_numpy(m)


def base_name(f):
    """RiceSeg 基名：BACTERAILBLIGHT3_001 -> BACTERAILBLIGHT3（同叶片不跨集）"""
    return re.sub(r"_\d+$", "", os.path.splitext(f)[0])


def build_items(dataset):
    if dataset == "riceg5932":
        M = os.path.join(DATA, "riceg5932/mask-vesrion1")
        I = os.path.join(DATA, "sethy/Rice Leaf Disease Images")
        groups = {}
        for c in CLS:
            for f in os.listdir(os.path.join(I, c)):
                groups.setdefault(base_name(f), []).append(
                    (os.path.join(I, c, f), os.path.join(M, c, f)))
        keys = sorted(groups)
        random.Random(args_seed[0]).shuffle(keys)
        n = len(keys)
        tr, va = keys[: int(n * 0.8)], keys[int(n * 0.8): int(n * 0.9)]
        te = keys[int(n * 0.9):]
        f = lambda ks: [p for k in ks for p in groups[k]]
        return f(tr), f(va), f(te), 60

    if dataset == "kaggle450":
        R = os.path.join(DATA, "kaggle450/RiceLeafDisease")
        tr, te = [], []
        for c in ["b150", "bb150", "bs150"]:
            ji, md = os.path.join(R, c, "JPEGImages"), os.path.join(R, c, "SegmentationClass2")
            stems = sorted(os.path.splitext(f)[0] for f in os.listdir(md) if f.endswith(".png"))
            for i, s in enumerate(stems):
                ip = os.path.join(ji, s + ".jpg")
                if not os.path.exists(ip):
                    continue
                # 病斑索引按类别不同，随样本一起携带（b150=3 / bb150=4 / bs150=2）
                (tr if i < 118 else te).append(
                    (ip, os.path.join(md, s + ".png"), LESION[c]))
        # 注意：三个子类的病斑索引并不相同（3/4/2），必须逐样本携带，
        # 不能用同一个全局索引——否则 b150/bb150 会被读成全背景（静默失败）。
        te.sort(key=lambda t: t[0])
        return tr, te[:16], te[16:], "kaggle"

    if dataset == "roboflow":
        R = os.path.join(DATA, "roboflow4176")
        def read(split):
            out = []
            for line in open(os.path.join(R, "splits_grouped", split + ".txt")):
                rel = line.strip()
                if not rel:
                    continue
                sp, fn = rel.split("/")
                stem = os.path.splitext(fn)[0]
                out.append((os.path.join(R, sp, fn),
                            os.path.join(R, "masks_" + sp, stem + ".png")))
            return out
        # Roboflow 掩码是 0/1 编码，阈值必须为 0（用 60 会得到全空掩码 → 静默失败）
        return read("train"), read("val"), read("test"), 0

    if dataset == "plantseg":
        R = os.path.join(DATA, "plantseg115")
        def read(split):
            d, a = os.path.join(R, "images", split), os.path.join(R, "annotations", split)
            out = []
            for f in os.listdir(d):
                stem = os.path.splitext(f)[0]
                for ext in (".png", ".PNG"):
                    mp = os.path.join(a, stem + ext)
                    if os.path.exists(mp):
                        out.append((os.path.join(d, f), mp))
                        break
            return out
        te = read("test")
        # 额外收集水稻子集（用元数据里的 Split 字段定位，与目录划分一致）
        try:
            import pandas as pd
            df = pd.read_csv(os.path.join(R, "Metadatav2.csv"))
            names = set(df[df.Plant == "Rice"]["Name"])
            rice = [it for it in te if os.path.basename(it[0]) in names]
            if rice:
                SUBSET_TEST["rice"] = rice
        except Exception as e:
            print("[warn] 水稻子集收集失败:", e, flush=True)
        return read("train"), read("val"), te, 0

    raise ValueError(dataset)


# ---------------- 模型 ----------------
def build_model(name, num_classes=2):
    import sys
    sys.path.insert(0, "/root/autodl-tmp/refs")
    sys.path.insert(0, "/root/autodl-tmp/refs/MambaVision")
    if name == "hmoe":
        from hmoe_seg import HMoESeg
        return HMoESeg(num_classes=num_classes)
    if name == "hmoe2":      # 异构双专家版：去掉死重的 Prior 专家（诊断结论见 findings F-16）
        from hmoe_seg import HMoESeg
        return HMoESeg(num_classes=num_classes, expert_types=("attn", "ssm"), topk=2)
    if name == "hmoe1":      # 单专家：多源实验里作为"同架构、单骨干"的对照
        from hmoe_seg import HMoESeg
        return HMoESeg(num_classes=num_classes, expert_types=("attn",), topk=1)
    if name == "hmoe2s2":    # 双专家 + 把 MoE 从 1/32 提到 1/16（原设计专家只看 16x16，细节太少）
        from hmoe_seg import HMoESeg
        return HMoESeg(num_classes=num_classes, expert_types=("attn", "ssm"),
                       topk=2, hmoe_stage=2)
    if name.startswith("mamba_vision"):
        from wrappers import BackboneSeg
        return BackboneSeg(name, num_classes=num_classes)
    if name == "deeplabv3plus_r50":
        from wrappers import DeepLabV3Plus
        return DeepLabV3Plus(num_classes=num_classes, pretrained=False)
    if name == "deeplabv3plus_r50_pt":
        from wrappers import DeepLabV3Plus
        return DeepLabV3Plus(num_classes=num_classes, pretrained=True)
    if name == "fcn_r50":
        from wrappers import FCNResNet50
        return FCNResNet50(num_classes=num_classes, pretrained=False)
    # 2026-11-18 新增的三个替补模型（适配层见 bench/ext_models.py）
    if name == "lale_w":     # 加宽版 LALE（参数对齐到 ~5M，回答"同参数下谁赢"）
        sys.path.insert(0, "/root/autodl-tmp/bench")
        from ext_models import LALEWrapper
        return LALEWrapper(num_classes=num_classes, dims=(56, 112, 224, 448), depths=(1, 1, 1, 1))
    if name in ("lale", "mobilemamba", "firesegunet", "tinyvim", "mambalite", "mixercseg", "bevanet", "pranetv2", "scrwkv", "lidarmamba", "mkunet", "kanwavemamba"):
        sys.path.insert(0, "/root/autodl-tmp/bench")
        from ext_models import build_ext
        return build_ext(name, num_classes=num_classes)
    raise ValueError(name)


# ---------------- 指标 ----------------
def _bnd(m, k=5):
    """边界带（对 GT 与预测各做腐蚀，取差集并集）"""
    p = F.max_pool2d(m, k, 1, k // 2)
    e = -F.max_pool2d(-m, k, 1, k // 2)
    return p - e


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    inter = denom = correct = total = 0
    tp = fp = fn = 0
    b_tp = b_fp = b_fn = 0
    # pixel-level AP：老师要求表里有 mAP。语义分割没有 mAP，但有等价物——
    # 把前景当正类，扫阈值得到 P/R 曲线，算 AP（0~100）。口径写清楚即可。
    THR = [i / 20 for i in range(1, 20)]      # 0.05 ~ 0.95
    ap_tp = [0.0] * len(THR)
    ap_fp = [0.0] * len(THR)
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with torch.cuda.amp.autocast(enabled=False):
            out = model(x)
            if out.shape[-2:] != y.shape[-2:]:
                out = F.interpolate(out, size=y.shape[-2:], mode="bilinear", align_corners=False)
        prob = torch.sigmoid(out[:, 1:2])
        pred = (prob > 0.5).float()
        g = y
        inter += (pred * g).sum().item()
        denom += ((pred + g) > 0).sum().item()
        correct += (pred == g).sum().item()
        total += g.numel()
        tp += (pred * g).sum().item()
        fp += (pred * (1 - g)).sum().item()
        fn += ((1 - pred) * g).sum().item()
        # 边界 IoU（带内比较，k=5）
        pg, gg = _bnd(pred, 5), _bnd(g, 5)
        band = ((pg + gg) > 0).float()
        b_tp += ((pred * g) * band).sum().item()
        b_fp += ((pred * (1 - g)) * band).sum().item()
        b_fn += (((1 - pred) * g) * band).sum().item()
        for i, t in enumerate(THR):
            p = (prob > t).float()
            ap_tp[i] += (p * g).sum().item()
            ap_fp[i] += (p * (1 - g)).sum().item()
    iou_fg = tp / max(1e-9, tp + fp + fn)
    tn = total - tp - fp - fn
    iou_bg = tn / max(1e-9, tn + fp + fn)     # 修正：(TN)/(TN+FP+FN)
    b_iou = b_tp / max(1e-9, b_tp + b_fp + b_fn)
    # 全点插值 AP（前景为正类）
    rec = [ap_tp[i] / max(1e-9, tp + fn) for i in range(len(THR))]
    prec = [ap_tp[i] / max(1e-9, ap_tp[i] + ap_fp[i]) for i in range(len(THR))]
    order = sorted(range(len(THR)), key=lambda i: rec[i])
    ap, prev_r = 0.0, 0.0
    for i in order:
        ap += (rec[i] - prev_r) * prec[i]
        prev_r = rec[i]
    return dict(mIoU=100 * (iou_fg + iou_bg) / 2, mAcc=100 * correct / total,
                Dice=100 * 2 * tp / max(1e-9, 2 * tp + fp + fn),
                IoU_fg=100 * iou_fg, IoU_bg=100 * iou_bg,
                BoundaryIoU=100 * b_iou, pixelAP=100 * ap, mpIoU=100 * (iou_fg + iou_bg) / 2)


@torch.no_grad()
def measure_complexity(model, size, dev, bs=1, warmup=5, iters=20):
    """参数量 / FLOPs / FPS / 延迟 / 峰值显存"""
    import thop
    model.eval()
    x = torch.randn(bs, 3, size, size).to(dev)
    try:
        model(x)
        flops, _ = thop.profile(model, inputs=(x,), verbose=False)
        flops = flops / 1e9
    except Exception:
        flops = None
    # thop.profile 会给每个 module 注册 total_ops/total_params 两个 buffer，
    # 不清理就会**写进 best.pth**，导致用全新模型 load_state_dict(strict=True) 直接报错。
    # （2026-11-18 实测：分析脚本加载权重失败，根因就是这里）
    for m in model.modules():
        for k in ("total_ops", "total_params"):
            if k in getattr(m, "_buffers", {}):
                del m._buffers[k]
    # 计时必须用 CUDA Event：perf_counter 会把 kernel 启动开销算进去，
    # 小模型/小分辨率下会把延迟系统性高估 4~5ms（本项目已实测过这个坑）
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        end_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            start_ev[i].record()
            model(x)
            end_ev[i].record()
        torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(start_ev, end_ev)]
    dt = sum(times) / len(times) / 1000.0     # 秒
    return dict(flops_G=round(flops, 2) if flops else None,
                fps=round(bs / dt, 1), latency_ms=round(dt * 1000, 1),
                peak_mem_GB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))


def _acquire_gpu_lock(max_wait_s=600):
    """GPU 互斥锁：同一时刻只允许一个训练进程。

    为什么需要：2026-11-19 有非队列进程（巡检窗口自行启动）长期占用 12GB，
    导致队列里后续 4 个任务全部 OOM，白跑 2.5 小时。
    提示词层面的"禁止"拦不住并发，只能在系统层面互斥。

    抢不到就阻塞等待，最多 10 分钟；超时退出码 3（调用方据此判断"是排队失败，不是模型失败"）。
    """
    import fcntl
    import time as _time
    lock_path = "/root/autodl-tmp/logs/gpu.lock"
    try:
        os.makedirs(os.path.dirname(lock_path), exist_ok=True)
        fh = open(lock_path, "w")
    except OSError:
        return None                     # 本地调试没有该目录，直接放行
    waited = 0
    while waited < max_wait_s:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "?"
            fh.write(f"pid={os.getpid()} tag={tag}\n")
            fh.flush()
            return fh
        except (BlockingIOError, OSError):
            _time.sleep(10)
            waited += 10
    print(f"[gpu-lock] 等待 {max_wait_s}s 仍未获得 GPU 锁（其他训练在跑），退出", flush=True)
    sys.exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--epochs", type=int, default=0, help="0 = 用该数据集的统一 epoch")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张图（调试）")
    ap.add_argument("--amp", action="store_true",
                    help="开混合精度。注意：HMoE 在 fp16 下第 2 步即 NaN，默认关闭")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cache", default="", help="预解码缓存目录（precache.py 产出）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--channels_last", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile（首批步慢，之后快数倍）")
    ap.add_argument("--tf32", action="store_true", help="允许 TF32 matmul（Ada/Ampere 上显著加速）")
    ap.add_argument("--warmup", type=int, default=0,
                    help="线性预热步数（0=关，保持旧协议。深 MoE 建议 300）")
    ap.add_argument("--aux_balance", type=float, default=0.0,
                    help="MoE 负载均衡损失权重（0=关，保持旧协议；模型设计建议 0.01）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（多种子实验用）")
    ap.add_argument("--multi", default="",
                    help="多源混训，如 riceg5932=1,plantseg=1,roboflow=1,kaggle450=1（权重=重复次数）")
    ap.add_argument("--multi_root", default="/root/autodl-tmp/cache")
    ap.add_argument("--deterministic", action="store_true",
                    help="关 cudnn.benchmark 并启用确定性算法（同种子可复现，稍慢）")
    args = ap.parse_args()

    # 系统层面的 GPU 互斥：抢不到锁就排队等待，避免和别的进程抢显存导致双方 OOM
    _gpu_lock = _acquire_gpu_lock()

    dev = "cuda"
    # cudnn.benchmark=True 会让每次运行选出不同算法 → 同种子也复现不了（本项目踩过：
    # 相同超参+seed 的两次 160ep 运行，一次收敛到 0.24，一次卡在 0.48）
    torch.backends.cudnn.benchmark = not args.deterministic
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:      # torch < 1.11
            torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    if args.epochs <= 0:
        args.epochs = EPOCHS[args.dataset]
    tr, va, te, th = build_items(args.dataset)
    if args.limit:
        tr = tr[: args.limit]; va = va[: max(1, args.limit // 5)]
    tag = args.tag or f"{args.dataset}_{args.model}"
    outdir = f"/root/autodl-tmp/runs/{tag}"
    os.makedirs(outdir, exist_ok=True)

    # Kaggle 的掩码是类别索引，且**每个子类的病斑索引不同**，必须逐样本取
    if th == "kaggle":
        class KDS(Dataset):
            def __init__(self, items):
                self.items = items

            def __len__(self):
                return len(self.items)

            def __getitem__(self, i):
                ip, mp, les = self.items[i]
                im = Image.open(ip).convert("RGB").resize((args.size, args.size), Image.BILINEAR)
                mk = np.array(Image.open(mp).resize((args.size, args.size), Image.NEAREST))
                if mk.ndim == 3:
                    mk = mk[..., 0]
                m = (mk == les).astype(np.float32)
                a = (np.array(im, dtype=np.float32) / 255.0 - MEAN) / STD
                return torch.from_numpy(a.transpose(2, 0, 1)), torch.from_numpy(m)[None]
        trs, vas, tes = KDS(tr), KDS(va), KDS(te)
    else:
        trs = SegDS(tr, args.size, th, aug=True)
        vas = SegDS(va, args.size, th)
        tes = SegDS(te, args.size, th)

    # 缓存模式：直接读 memmap，零解码
    if args.cache:
        cm = json.load(open(os.path.join(args.cache, "meta.json")))
        sp = cm["splits"]
        trs = CacheDS(sp["train"]["img"], sp["train"]["msk"], args.size, aug=True)
        vas = CacheDS(sp["val"]["img"], sp["val"]["msk"], args.size)
        tes = CacheDS(sp["test"]["img"], sp["test"]["msk"], args.size)
        print(f"[cache] {args.cache} | train {len(trs)} val {len(vas)} test {len(tes)}", flush=True)

    multi_test = None
    if args.multi:
        sys.path.insert(0, "/root/autodl-tmp/bench")
        from multi_dataset import MultiCacheDS, per_dataset_test_loaders
        trs = MultiCacheDS(args.multi, args.multi_root, args.size, split="train", aug=True)
        vas = MultiCacheDS(args.multi, args.multi_root, args.size, split="val", aug=False)
        multi_test = per_dataset_test_loaders(args.multi, args.multi_root, args.size,
                                              bs=args.bs, workers=min(4, args.workers))
        print(f"[multi] 混训总量 train={len(trs)} val={len(vas)}；测试集 {len(multi_test)} 个", flush=True)

    nw = args.workers
    kw = dict(num_workers=nw, pin_memory=True,
              persistent_workers=(nw > 0), prefetch_factor=(4 if nw > 0 else None))
    dl_tr = DataLoader(trs, batch_size=args.bs, shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(vas, batch_size=args.bs, shuffle=False, **kw)
    dl_te = DataLoader(tes, batch_size=args.bs, shuffle=False, **kw)

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    model = build_model(args.model).to(dev)
    if args.compile:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[opt] torch.compile 已启用", flush=True)
        except Exception as e:
            print("[opt] torch.compile 失败，退回 eager:", e, flush=True)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    cx = measure_complexity(model, args.size, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # 懒创建的层（如 BackboneSeg 的 FPN head 在首次 forward 里才建）不会进优化器，
    # 会静默不训练。这里核对一次，差超过 0.1% 就报警。
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    n_all = sum(p.numel() for p in model.parameters())
    if abs(n_opt - n_all) > 0.001 * max(1, n_all):
        print(f"[warn] 优化器覆盖 {n_opt/1e6:.3f}M / 模型 {n_all/1e6:.3f}M 参数，"
              f"差额 {(n_all-n_opt)/1e6:.3f}M 可能是懒创建层（不会被训练）", flush=True)
    if args.aux_balance > 0:
        if args.model != "hmoe":
            raise SystemExit("--aux_balance 只对 --model hmoe 有意义")
        from hmoe_seg import load_balance_loss   # build_model 已把 refs 加入 sys.path
    total_it = max(1, len(dl_tr) * args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    print(f"[{tag}] {args.dataset} | train {len(tr)} val {len(va)} test {len(te)} | "
          f"{args.model} {nparam:.2f}M {cx['flops_G']}G {cx['fps']}FPS | "
          f"{args.epochs}ep bs{args.bs} {args.size}px", flush=True)
    mon = TrainMonitor(MonitorConfig(), out_dir=outdir, tag=tag)
    mon.start()
    t_start = time.time()

    it = 0
    best = 0
    try:
      for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        t_wait = t_comp = 0.0
        t_prev = time.time()
        for x, y in dl_tr:
            t_b = time.time()
            t_wait += t_b - t_prev
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if args.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            # 线性预热 + 线性衰减。warmup=0 时退化为原来的纯线性衰减（旧协议不变）
            if args.warmup > 0 and it < args.warmup:
                lr = args.lr * (it + 1) / args.warmup
            else:
                prog = (it - args.warmup) / max(1, total_it - args.warmup)
                lr = args.lr * max(0.0, 1.0 - prog)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.cuda.amp.autocast(enabled=args.amp):
                if args.aux_balance > 0:
                    out, auxm = model(x, return_aux=True)
                else:
                    out, auxm = model(x), None
                if out.shape[-2:] != y.shape[-2:]:
                    out = F.interpolate(out, size=y.shape[-2:], mode="bilinear", align_corners=False)
                ce = F.cross_entropy(out.float(), y[:, 0].long())
                pr = torch.sigmoid(out[:, 1:2].float())
                dice = 1 - (2 * (pr * y).sum() + 1) / ((pr + y).sum() + 1)
                loss = ce + 0.5 * dice
                if auxm is not None:
                    # 负载均衡项：防止路由塌缩到单一专家（模型设计里写了，但此前从未接进 loss）
                    loss = loss + args.aux_balance * load_balance_loss(auxm["routers"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            run += loss.item(); it += 1
            mon.on_step(it, loss=loss.item(), lr=lr, grad_norm=float(gn), n_samples=x.size(0))
            t_prev = time.time()
            t_comp += t_prev - t_b
        m = evaluate(model, dl_va, dev)
        tot_t = t_wait + t_comp
        wait_pct = 100 * t_wait / max(1e-6, tot_t)
        print(f"  ep{ep:3d}/{args.epochs} loss {run/max(1,len(dl_tr)):.4f} "
              f"[wait {wait_pct:.0f}% {t_comp/max(1,len(dl_tr))*1000:.0f}ms/it] "
              f"val mIoU {m['mIoU']:.2f} Dice {m['Dice']:.2f} fgIoU {m['IoU_fg']:.2f} "
              f"{time.time()-t0:.0f}s", flush=True)
        if m["mIoU"] > best and math.isfinite(run / max(1, len(dl_tr))):
            best = m["mIoU"]
            ck = os.path.join(outdir, "best.pth")
            torch.save(model.state_dict(), ck)
            mon.on_checkpoint(ck, is_best=True)
        mon.on_epoch(ep, train_loss=run / max(1, len(dl_tr)), val_metrics=m,
                     extra={"best": round(best, 2)})

    except Exception as e:
        mon.on_error("train_loop", e)
        mon.finish()
        raise
    train_h = (time.time() - t_start) / 3600
    if os.path.exists(os.path.join(outdir, "best.pth")):
        model.load_state_dict(torch.load(os.path.join(outdir, "best.pth")))
    per_ds = None
    if multi_test:
        per_ds = {name: {k: round(v, 2) for k, v in evaluate(m, dl, dev).items()}
                  for name, dl in multi_test.items()}
        for name, d in per_ds.items():
            print(f"  [test {name}] mIoU {d['mIoU']:.2f} fgIoU {d['IoU_fg']:.2f} Dice {d['Dice']:.2f}", flush=True)
        keys = ["mIoU", "mAcc", "Dice", "IoU_fg", "IoU_bg", "BoundaryIoU", "pixelAP"]
        tm = {k: float(np.mean([d[k] for d in per_ds.values()])) for k in keys}
        tm["mpIoU"] = tm["mIoU"]
    else:
        tm = evaluate(model, dl_te, dev)
    res = dict(dataset=args.dataset + ("|multi:" + args.multi if args.multi else ""),
               model=args.model, year=args.year if hasattr(args, "year") else "",
               params_M=round(nparam, 2), **cx,
               epochs=args.epochs, bs=args.bs, size=args.size,
               n_train=len(trs), n_val=len(vas),
               n_test=sum(len(dl.dataset) for dl in multi_test.values()) if multi_test else len(te),
               train_time_h=round(train_h, 2),
               best_val_mIoU=round(best, 2),
               **{k: round(v, 2) for k, v in tm.items()})
    if per_ds:
        res["per_dataset"] = per_ds
    # 额外：作物子集指标（如 PlantSeg 的水稻 32 张）
    for name, items in SUBSET_TEST.items():
        try:
            dss = SegDS(items, args.size, 0)
            dls = DataLoader(dss, batch_size=args.bs, shuffle=False, num_workers=0)
            sm = evaluate(model, dls, dev)
            for k, v in sm.items():
                res[f"{name}_{k}"] = round(v, 2)
            res[f"{name}_n"] = len(items)
            print(f"  [{name} 子集 n={len(items)}] mIoU {sm['mIoU']:.2f} Dice {sm['Dice']:.2f}", flush=True)
        except Exception as e:
            print(f"  [{name} 子集评估失败] {e}", flush=True)

    json.dump(res, open(os.path.join(outdir, "metrics.json"), "w"), indent=2, ensure_ascii=False)
    print("TEST:", json.dumps(res, ensure_ascii=False))
    mon.finish()


if __name__ == "__main__":
    main()
