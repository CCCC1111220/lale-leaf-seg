# -*- coding: utf-8 -*-
"""db.py 自测：建表 + 插入 + 各查询 + 喷药记录。"""
import datetime

import db

print("init_db ->", db.init_db())

rec = {
    "device_sn": "TEST-SN-01",
    "plot_code": "A3",
    "plant_id": "A3-001",
    "x": 1.2,
    "y": 3.4,
    "ratio": 0.246,
    "level": "重度",
    "img_path": "static/uploads/orig/test.jpg",
    "mask_path": "static/uploads/mask/test.png",
    "shot_at": datetime.datetime.now(),
    "source": "cloud",
}
rid = db.insert_inspection(rec)
print("insert_inspection ->", rid)

sid = db.insert_spray_log(rid, 120.5, 800)
print("insert_spray_log ->", sid)

print("records ->", db.query_records(plot_code="A3", size=5))
print("stats ->", db.query_stats(7))
print("map ->", db.query_map("A3"))
print("SELFTEST_DONE")