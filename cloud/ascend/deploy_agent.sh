#!/bin/bash
set -e
T="${AGENT_TOKEN:?please export AGENT_TOKEN}"

mkdir -p /opt/leafbot/agent
cp /tmp/control_server.py /opt/leafbot/agent/control_server.py
cp /tmp/leafbot-agent.service /etc/systemd/system/leafbot-agent.service
cp /tmp/leafbot_nginx.conf /etc/nginx/sites-available/leafbot

systemctl daemon-reload
systemctl enable leafbot-agent >/dev/null 2>&1 || true
systemctl restart leafbot-agent

nginx -t && systemctl reload nginx
sleep 1

echo "-- agent direct health --"; curl -s http://127.0.0.1:9000/health; echo
echo "-- via nginx /agent/health --"; curl -s http://127.0.0.1:8080/agent/health; echo
echo "-- push --";   curl -s -XPOST -H "X-Token: $T" -d '{"cmd":"echo hello_from_agent"}' http://127.0.0.1:9000/push; echo
echo "-- next --";   curl -s -H "X-Token: $T" "http://127.0.0.1:9000/next"; echo
echo "-- result --"; curl -s -XPOST -H "X-Token: $T" -d '{"id":1,"out":"hello_from_agent"}' http://127.0.0.1:9000/result; echo
echo "-- results --";curl -s -H "X-Token: $T" "http://127.0.0.1:9000/results"; echo
echo "-- active --"; systemctl is-active leafbot-agent
echo DEPLOY_AGENT_DONE