# -*- coding: utf-8 -*-
"""数据库访问层。

- 用 pymysql，每次请求新建连接（简单优先，不引入连接池）
- 所有查询均为参数化，防 SQL 注入
- 返回值统一为 dict 或 list[dict]，datetime 自动转字符串
"""
import datetime
import os

import pymysql
from pymysql.cursors import DictCursor

from config import config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_conn(with_db=True):
    """新建数据库连接。with_db=False 用于建库阶段（库可能还不存在）。"""
    kwargs = dict(
        host=config.DB_HOST,
        port=config.DB_PORT,
        user=config.DB_USER,
        password=config.DB_PASS,
        charset="utf8mb4",
        cursorclass=DictCursor,
        autocommit=False,
    )
    if with_db:
        kwargs["database"] = config.DB_NAME
    return pymysql.connect(**kwargs)


def _jsonify_row(row):
    """把行里的 datetime/date 转成字符串，便于 JSON 序列化。"""
    if row is None:
        return None
    out = {}
    for k, v in row.items():
        if isinstance(v, (datetime.datetime, datetime.date)):
            out[k] = v.strftime("%Y-%m-%d %H:%M:%S")
        else:
            out[k] = v
    return out


def _split_sql(sql_text):
    """按分号切分 SQL（忽略注释行与空行），用于执行 init_db.sql。"""
    statements, buf = [], []
    for line in sql_text.splitlines():
        s = line.strip()
        if not s or s.startswith("--"):
            continue
        buf.append(line)
        if s.endswith(";"):
            statements.append("\n".join(buf))
            buf = []
    if buf:
        statements.append("\n".join(buf))
    return statements


def init_db(sql_file=None):
    """执行建表脚本（CREATE DATABASE / TABLE IF NOT EXISTS，幂等）。"""
    if sql_file is None:
        sql_file = os.path.join(BASE_DIR, "init_db.sql")
    with open(sql_file, "r", encoding="utf-8") as f:
        statements = _split_sql(f.read())
    conn = get_conn(with_db=False)  # 建库阶段不带 database
    try:
        with conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)
        conn.commit()
    finally:
        conn.close()
    return len(statements)


def insert_inspection(rec):
    """插入一条巡检记录，返回自增 id。rec 为 dict。"""
    sql = (
        "INSERT INTO inspection "
        "(device_sn, plot_code, plant_id, x, y, ratio, level, img_path, mask_path, shot_at, source) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
    )
    params = (
        rec.get("device_sn", "unknown"),
        rec["plot_code"],
        rec.get("plant_id"),
        rec.get("x"),
        rec.get("y"),
        rec["ratio"],
        rec["level"],
        rec.get("img_path"),
        rec.get("mask_path"),
        rec.get("shot_at", datetime.datetime.now()),
        rec.get("source", "cloud"),
    )
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rid = cur.lastrowid
        conn.commit()
        return rid
    finally:
        conn.close()


def insert_spray_log(inspection_id, volume_ml=None, duration_ms=None):
    """插入一条喷药记录，返回自增 id。"""
    sql = "INSERT INTO spray_log (inspection_id, volume_ml, duration_ms) VALUES (%s,%s,%s)"
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (inspection_id, volume_ml, duration_ms))
            rid = cur.lastrowid
        conn.commit()
        return rid
    finally:
        conn.close()


def query_records(plot_code=None, level=None, start=None, end=None, page=1, size=20):
    """分页查询巡检记录，支持地块/严重度/时间范围筛选。"""
    page = max(1, int(page))
    size = min(200, max(1, int(size)))
    where, params = [], []
    if plot_code:
        where.append("plot_code=%s")
        params.append(plot_code)
    if level:
        where.append("level=%s")
        params.append(level)
    if start:
        where.append("shot_at>=%s")
        params.append(start)
    if end:
        where.append("shot_at<=%s")
        params.append(end)
    wc = ("WHERE " + " AND ".join(where)) if where else ""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS c FROM inspection " + wc, params)
            total = cur.fetchone()["c"]
            cur.execute(
                "SELECT * FROM inspection " + wc + " ORDER BY shot_at DESC LIMIT %s OFFSET %s",
                params + [size, (page - 1) * size],
            )
            rows = cur.fetchall()
        return {"total": int(total), "page": page, "size": size, "items": [_jsonify_row(r) for r in rows]}
    finally:
        conn.close()


def query_stats(days=7):
    """汇总统计：总数、病株数、各档数量、平均占比、累计喷药量。"""
    days = int(days)
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS c, "
                "COALESCE(SUM(ratio>0),0) AS d, "
                "COALESCE(AVG(ratio),0) AS a, "
                "COALESCE(SUM(level='轻度'),0) AS l, "
                "COALESCE(SUM(level='中度'),0) AS m, "
                "COALESCE(SUM(level='重度'),0) AS h "
                "FROM inspection WHERE shot_at >= (NOW() - INTERVAL %s DAY)",
                (days,),
            )
            r = cur.fetchone()
            cur.execute(
                "SELECT COALESCE(SUM(s.volume_ml),0) AS v FROM spray_log s "
                "JOIN inspection i ON s.inspection_id=i.id "
                "WHERE i.shot_at >= (NOW() - INTERVAL %s DAY)",
                (days,),
            )
            v = cur.fetchone()["v"]
        return {
            "total": int(r["c"] or 0),
            "diseased": int(r["d"] or 0),
            "level_count": {"轻度": int(r["l"] or 0), "中度": int(r["m"] or 0), "重度": int(r["h"] or 0)},
            "avg_ratio": round(float(r["a"] or 0), 4),
            "spray_ml": round(float(v or 0), 1),
        }
    finally:
        conn.close()


def query_map(plot_code=None):
    """返回地图点位数据（可按地块筛选）。"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if plot_code:
                cur.execute(
                    "SELECT id, plot_code, plant_id, x, y, ratio, level, shot_at "
                    "FROM inspection WHERE plot_code=%s ORDER BY shot_at DESC",
                    (plot_code,),
                )
            else:
                cur.execute(
                    "SELECT id, plot_code, plant_id, x, y, ratio, level, shot_at "
                    "FROM inspection ORDER BY shot_at DESC"
                )
            rows = cur.fetchall()
        return [_jsonify_row(r) for r in rows]
    finally:
        conn.close()