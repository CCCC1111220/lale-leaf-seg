#!/bin/bash
B=http://127.0.0.1:5000
echo "--- 页面 HTTP 状态 ---"
for u in / /records /map /upload /static/css/style.css /static/js/app.js; do
  code=$(curl -s -o /dev/null -w '%{http_code}' "$B$u")
  echo "$u -> $code"
done
echo "--- 首页标题 ---"
curl -s "$B/" | grep -o '<title>[^<]*</title>' | head -1
echo "--- 上传页拖拽区 ---"
curl -s "$B/upload" | grep -c 'id="drop"'
echo "--- 记录页表格 ---"
curl -s "$B/records" | grep -c '<table>'
echo "PAGES_DONE"