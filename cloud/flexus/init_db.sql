-- 烟叶机器人云端数据库初始化脚本
-- 用法：mysql -u root -p < init_db.sql
CREATE DATABASE IF NOT EXISTS leafbot DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE leafbot;

-- 地块
CREATE TABLE IF NOT EXISTS plot (
  id          INT PRIMARY KEY AUTO_INCREMENT,
  code        VARCHAR(32)  NOT NULL UNIQUE COMMENT '地块编号，如 A3',
  name        VARCHAR(64)  COMMENT '地块名称',
  area_m2     FLOAT        COMMENT '面积（平方米）',
  created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 设备
CREATE TABLE IF NOT EXISTS device (
  id          INT PRIMARY KEY AUTO_INCREMENT,
  sn          VARCHAR(64) NOT NULL UNIQUE COMMENT '小车编号',
  model       VARCHAR(64) COMMENT '型号，如 Jetson Orin Nano',
  last_seen   DATETIME    COMMENT '最后一次心跳时间',
  status      VARCHAR(16) DEFAULT 'offline' COMMENT 'online / offline'
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 巡检记录（核心表）
CREATE TABLE IF NOT EXISTS inspection (
  id          BIGINT PRIMARY KEY AUTO_INCREMENT,
  device_sn   VARCHAR(64)  NOT NULL,
  plot_code   VARCHAR(32)  NOT NULL,
  plant_id    VARCHAR(64)  COMMENT '植株编号，如 A3-017',
  x           FLOAT        COMMENT '地块内相对坐标 X（米）',
  y           FLOAT        COMMENT '地块内相对坐标 Y（米）',
  ratio       FLOAT        NOT NULL COMMENT '病斑面积占比 0~1',
  level       VARCHAR(8)   NOT NULL COMMENT '轻度 / 中度 / 重度',
  img_path    VARCHAR(255) COMMENT '原图相对路径',
  mask_path   VARCHAR(255) COMMENT '掩码图相对路径',
  shot_at     DATETIME     NOT NULL COMMENT '拍摄时间',
  upload_at   DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '入库时间',
  source      VARCHAR(16)  DEFAULT 'local' COMMENT 'local=端侧算完上传 / cloud=云端算的',
  INDEX idx_plot_time (plot_code, shot_at),
  INDEX idx_level (level)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 喷药记录
CREATE TABLE IF NOT EXISTS spray_log (
  id          BIGINT PRIMARY KEY AUTO_INCREMENT,
  inspection_id BIGINT   NOT NULL,
  volume_ml   FLOAT      COMMENT '喷药量（毫升）',
  duration_ms INT        COMMENT '喷射时长',
  sprayed_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (inspection_id) REFERENCES inspection(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;