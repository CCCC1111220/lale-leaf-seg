# -*- coding: utf-8 -*-
"""集中配置：全部从环境变量读取，带默认值，不把参数写死在代码里。"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config(object):
    # ---------- 数据库（本机自建 MySQL） ----------
    DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
    DB_PORT = int(os.getenv("DB_PORT", "3306"))
    DB_USER = os.getenv("DB_USER", "leafbot")
    DB_PASS = os.getenv("DB_PASS", "")
    DB_NAME = os.getenv("DB_NAME", "leafbot")

    # ---------- Redis（本机自建，存小车实时状态） ----------
    REDIS_HOST = os.getenv("REDIS_HOST", "127.0.0.1")
    REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

    # ---------- Flask / 服务 ----------
    PORT = int(os.getenv("PORT", "5000"))
    SECRET_KEY = os.getenv("SECRET_KEY", "leafbot-dev-change-me")

    # ---------- 模型与文件路径 ----------
    MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(BASE_DIR, "models", "tobacco.onnx"))
    UPLOAD_ORIG = os.path.join(BASE_DIR, "static", "uploads", "orig")
    UPLOAD_MASK = os.path.join(BASE_DIR, "static", "uploads", "mask")
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 上传上限 10MB

    # ---------- 严重度阈值（可配置；比赛若有官方口径只改这里） ----------
    # ratio = 病斑像素数 / 叶片像素数
    LEVEL_LIGHT = float(os.getenv("LEVEL_LIGHT", "0.05"))   # < 5% -> 轻度
    LEVEL_HEAVY = float(os.getenv("LEVEL_HEAVY", "0.15"))   # >=15% -> 重度；中间为中度

    # ---------- 推理参数（与训练/导出保持一致，勿随意改） ----------
    MODEL_INPUT_SIZE = int(os.getenv("MODEL_INPUT_SIZE", "512"))
    # ImageNet 归一化，0-255 尺度
    NORM_MEAN = (123.675, 116.28, 103.53)
    NORM_STD = (58.395, 57.12, 57.375)
    ORT_INTRA_THREADS = int(os.getenv("ORT_INTRA_THREADS", "2"))
    ORT_INTER_THREADS = int(os.getenv("ORT_INTER_THREADS", "1"))


config = Config()