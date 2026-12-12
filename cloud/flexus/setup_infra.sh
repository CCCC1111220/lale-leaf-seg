#!/bin/bash
# 烟叶机器人 - 基础设施安装与配置（MySQL + Redis），幂等
set -e
export DEBIAN_FRONTEND=noninteractive

DB_NAME=leafbot
DB_USER=leafbot
DB_PASS="${DB_PASS:-change_me}"

echo "[1/6] 安装 mysql-server / redis-server"
apt-get install -y mysql-server redis-server >/tmp/infra_apt.log 2>&1 || { apt-get update -y >>/tmp/infra_apt.log 2>&1; apt-get install -y mysql-server redis-server >>/tmp/infra_apt.log 2>&1; }

echo "[2/6] 配置 MySQL 内存限制 (buffer_pool=256M, performance_schema=OFF)"
CNF=/etc/mysql/mysql.conf.d/mysqld.cnf
if ! grep -q "innodb_buffer_pool_size" "$CNF"; then
cat >> "$CNF" <<'EOF'

# --- leafbot: 4G 机器内存限制 ---
innodb_buffer_pool_size = 256M
performance_schema = OFF
EOF
fi

echo "[3/6] 配置 Redis 内存限制 (maxmemory=256mb, allkeys-lru)"
RCNF=/etc/redis/redis.conf
if ! grep -q "maxmemory 256mb" "$RCNF"; then
cat >> "$RCNF" <<'EOF'

# --- leafbot ---
maxmemory 256mb
maxmemory-policy allkeys-lru
EOF
fi

echo "[4/6] 启动并开机自启"
systemctl enable mysql redis-server >/dev/null 2>&1 || true
systemctl restart mysql
systemctl restart redis-server

echo "[5/6] 建库建用户"
mysql -uroot <<SQL
CREATE DATABASE IF NOT EXISTS ${DB_NAME} DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS '${DB_USER}'@'localhost' IDENTIFIED BY '${DB_PASS}';
ALTER USER '${DB_USER}'@'localhost' IDENTIFIED BY '${DB_PASS}';
GRANT ALL PRIVILEGES ON ${DB_NAME}.* TO '${DB_USER}'@'localhost';
FLUSH PRIVILEGES;
SQL

echo "[6/6] 导入表结构"
mysql -uroot < /opt/leafbot/init_db.sql

echo "INFRA_DONE"