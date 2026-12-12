# -*- coding: utf-8 -*-
"""Flask 入口：健康检查 + 业务接口。

接口：/api/health /api/upload /api/sync_batch /api/records /api/stats /api/map /api/live
统一返回：{"code": 0, "msg": "ok", "data": ...}
"""
import base64
import datetime
import io
import json
import os
import uuid

import redis
from flask import Flask, jsonify, redirect, render_template, request
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge

import db
import infer
from config import config

ALLOWED_EXT = {"jpg", "jpeg", "png"}


def ok(data=None, msg="ok"):
    return jsonify({"code": 0, "msg": msg, "data": data})


def err(msg, code=1):
    return jsonify({"code": code, "msg": msg, "data": None})


def classify_level(ratio):
    """按 config 阈值把病斑占比分档：轻度/中度/重度。"""
    if ratio < config.LEVEL_LIGHT:
        return "轻度"
    if ratio > config.LEVEL_HEAVY:
        return "重度"
    return "中度"


def _allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def _now():
    return datetime.datetime.now()


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.config["SECRET_KEY"] = config.SECRET_KEY

    for d in (config.UPLOAD_ORIG, config.UPLOAD_MASK):
        os.makedirs(d, exist_ok=True)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(e):
        return err("文件超过 10MB 限制", 413)

    @app.errorhandler(Exception)
    def unhandled(e):
        # 兜底：未捕获异常统一返回 JSON，避免暴露 500 页面
        if isinstance(e, RequestEntityTooLarge):
            return err("文件超过 10MB 限制", 413)
        return err("服务器内部错误: %s" % e, 500)

    # ---------- 页面 ----------
    @app.route("/")
    def page_index():
        return render_template("index.html", active="index")

    @app.route("/records")
    def page_records():
        return render_template("records.html", active="records")

    @app.route("/map")
    def page_map():
        return render_template("map.html", active="map")

    @app.route("/heatmap")
    def page_heatmap_redirect():
        return redirect("/map")

    @app.route("/upload")
    def page_upload():
        return render_template("upload.html", active="upload")

    @app.route("/monitor")
    def page_monitor():
        return render_template("monitor.html", active="monitor")


    @app.route("/devices")
    def page_devices():
        return render_template("devices.html", active="devices")

    # ---------- 接口 ----------
    @app.route("/api/health")
    def health():
        return ok({"status": "ok"})

    @app.route("/api/upload", methods=["POST"])
    def upload():
        if "file" not in request.files:
            return err("缺少文件字段 file")
        f = request.files["file"]
        if not f.filename or not _allowed(f.filename):
            return err("只支持 jpg/png 图片")
        plot_code = request.form.get("plot_code")
        if not plot_code:
            return err("缺少 plot_code")
        try:
            x = float(request.form["x"]) if request.form.get("x") else None
            y = float(request.form["y"]) if request.form.get("y") else None
        except ValueError:
            return err("x/y 必须是数字")
        try:
            img = Image.open(f.stream)
            img.load()
        except Exception:
            return err("无法解析图片，请上传有效 jpg/png")

        ext = f.filename.rsplit(".", 1)[1].lower()
        ext = "jpg" if ext == "jpeg" else ext
        uid = uuid.uuid4().hex
        orig_name = uid + "." + ext
        mask_name = uid + ".png"
        orig_path = os.path.join(config.UPLOAD_ORIG, orig_name)
        mask_path = os.path.join(config.UPLOAD_MASK, mask_name)
        img.convert("RGB").save(orig_path)

        mask, ratio, infer_ms = infer.predict(img)
        infer.overlay(img, mask).save(mask_path)

        level = classify_level(ratio)
        rec = {
            "device_sn": request.form.get("device_sn", "cloud-upload"),
            "plot_code": plot_code,
            "plant_id": request.form.get("plant_id"),
            "x": x,
            "y": y,
            "ratio": ratio,
            "level": level,
            "img_path": "static/uploads/orig/" + orig_name,
            "mask_path": "static/uploads/mask/" + mask_name,
            "shot_at": _now(),
            "source": "cloud",
        }
        rid = db.insert_inspection(rec)
        return ok({
            "id": rid,
            "ratio": round(ratio, 4),
            "level": level,
            "mask_url": "/" + rec["mask_path"],
            "orig_url": "/" + rec["img_path"],
            "infer_ms": round(infer_ms, 1),
        })

    @app.route("/api/sync_batch", methods=["POST"])
    def sync_batch():
        data = request.get_json(silent=True)
        if not isinstance(data, list):
            return err("请求体应为 JSON 数组")
        count = 0
        for item in data:
            try:
                plot_code = item.get("plot_code")
                if not plot_code:
                    continue
                ratio = float(item.get("ratio", 0))
                level = item.get("level") or classify_level(ratio)
                img_path = None
                if item.get("img_base64"):
                    try:
                        raw = base64.b64decode(item["img_base64"])
                        img = Image.open(io.BytesIO(raw)).convert("RGB")
                        name = uuid.uuid4().hex + ".jpg"
                        img.save(os.path.join(config.UPLOAD_ORIG, name))
                        img_path = "static/uploads/orig/" + name
                    except Exception:
                        img_path = None
                rec = {
                    "device_sn": item.get("device_sn", "unknown"),
                    "plot_code": plot_code,
                    "plant_id": item.get("plant_id"),
                    "x": item.get("x"),
                    "y": item.get("y"),
                    "ratio": ratio,
                    "level": level,
                    "img_path": img_path,
                    "mask_path": None,
                    "shot_at": item.get("shot_at") or _now(),
                    "source": "local",
                }
                db.insert_inspection(rec)
                count += 1
            except Exception:
                continue
        return ok({"count": count})

    @app.route("/api/records")
    def records():
        return ok(db.query_records(
            plot_code=request.args.get("plot_code") or None,
            level=request.args.get("level") or None,
            start=request.args.get("start") or None,
            end=request.args.get("end") or None,
            page=request.args.get("page", 1),
            size=request.args.get("size", 20),
        ))

    @app.route("/api/stats")
    def stats():
        return ok(db.query_stats(request.args.get("days", 7)))

    @app.route("/api/map")
    def map_data():
        return ok(db.query_map(request.args.get("plot_code") or None))

    @app.route("/api/live")
    def live():
        try:
            r = redis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT, decode_responses=True)
            raw = r.get("leafbot:live")
            if raw:
                return ok(json.loads(raw))
        except Exception:
            pass
        return ok({"status": "offline"})

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=config.PORT)