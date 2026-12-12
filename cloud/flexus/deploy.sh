#!/bin/bash
# 烟叶机器人云端 - 一键部署脚本（Ubuntu 24.04，幂等，可重复执行）
set -e
APP=/opt/leafbot
DB_NAME=leafbot
DB_USER=leafbot
DB_PASS="${DB_PASS:-change_me}"
export DEBIAN_FRONTEND=noninteractive
step(){ echo -e "\n===== $1 ====="; }

step "1/10 安装系统依赖 (python3-venv nginx mysql-server redis-server)"
if ! command -v nginx >/dev/null 2>&1 || ! command -v mysqld >/dev/null 2>&1; then
  apt-get update -y >/dev/null 2>&1 || true
  apt-get install -y python3-venv nginx mysql-server redis-server >/dev/null 2>&1
  echo "已安装"
else
  echo "依赖已存在，跳过"
fi

step "2/10 MySQL 内存限制 (buffer_pool=256M, performance_schema=OFF)"
CNF=/etc/mysql/mysql.conf.d/mysqld.cnf
if ! grep -q innodb_buffer_pool_size "$CNF"; then
  printf '\n# leafbot\ninnodb_buffer_pool_size = 256M\nperformance_schema = OFF\n' >> "$CNF"
  echo "已写入 MySQL 配置"
else
  echo "MySQL 配置已存在，跳过"
fi

step "3/10 Redis 内存限制 (maxmemory=256mb, allkeys-lru)"
RCNF=/etc/redis/redis.conf
if ! grep -q 'maxmemory 256mb' "$RCNF"; then
  printf '\n# leafbot\nmaxmemory 256mb\nmaxmemory-policy allkeys-lru\n' >> "$RCNF"
  echo "已写入 Redis 配置"
else
  echo "Redis 配置已存在，跳过"
fi

step "4/10 启动并开机自启 MySQL / Redis"
systemctl enable mysql redis-server >/dev/null 2>&1 || true
systemctl restart mysql
systemctl restart redis-server
echo "mysql / redis-server 已重启"

step "5/10 建库建用户 + 导入表结构"
mysql -uroot <<SQL
CREATE DATABASE IF NOT EXISTS ${DB_NAME} DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS '${DB_USER}'@'localhost' IDENTIFIED BY '${DB_PASS}';
ALTER USER '${DB_USER}'@'localhost' IDENTIFIED BY '${DB_PASS}';
GRANT ALL PRIVILEGES ON ${DB_NAME}.* TO '${DB_USER}'@'localhost';
FLUSH PRIVILEGES;
SQL
mysql -uroot < "$APP/init_db.sql"
echo "数据库与表结构就绪"

step "6/10 虚拟环境与 Python 依赖"
cd "$APP"
if [ ! -x venv/bin/python ]; then
  python3 -m venv venv
  echo "已创建 venv"
fi
./venv/bin/pip install -q --upgrade pip -i https://repo.huaweicloud.com/repository/pypi/simple
./venv/bin/pip install -q -r requirements.txt -i https://repo.huaweicloud.com/repository/pypi/simple
echo "Python 依赖就绪"

step "7/10 配置 2G swap（若不存在）"
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile 2>/dev/null || dd if=/dev/zero of=/swapfile bs=1M count=2048
  chmod 600 /swapfile
  mkswap /swapfile >/dev/null
  swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  echo "已创建 2G swap"
else
  echo "swap 已存在，跳过"
fi

step "8/10 配置 nginx 反代 8080 -> 5000"
cat > /etc/nginx/sites-available/leafbot <<'NGINX'
server {
    listen 8080;
    server_name _;
    client_max_body_size 10m;
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 60s;
    }
}
NGINX
ln -sf /etc/nginx/sites-available/leafbot /etc/nginx/sites-enabled/leafbot
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl enable nginx >/dev/null 2>&1 || true
systemctl restart nginx
echo "nginx 8080 反代已生效"

step "9/10 配置 systemd 服务（开机自启 + 崩溃重启）"
cp "$APP/leafbot.service" /etc/systemd/system/leafbot.service
systemctl daemon-reload
systemctl enable leafbot >/dev/null 2>&1 || true
systemctl restart leafbot
echo "leafbot.service 已启动"

step "10/10 完成，检查状态"
sleep 2
systemctl --no-pager is-active leafbot nginx mysql redis-server
echo ""
echo "部署完成！访问： http://<公网IP>:8080"