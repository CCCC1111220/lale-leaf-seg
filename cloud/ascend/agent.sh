#!/bin/bash
# 昇腾端 agent：轮询 flex(443/https) 取命令、执行、回传结果
TOKEN="${AGENT_TOKEN:?please export AGENT_TOKEN}"
BASE="${AGENT_BASE:-https://your-ecs-eip/agent}"
while true; do
  resp=$(curl -sk -m 10 "$BASE/next?token=$TOKEN" 2>/dev/null)
  [ -z "$resp" ] && { sleep 2; continue; }
  id=$(printf '%s' "$resp" | python3 -c "import sys,json;print(json.load(sys.stdin).get('id',0))" 2>/dev/null)
  if [ -n "$id" ] && [ "$id" != "0" ]; then
    cmd=$(printf '%s' "$resp" | python3 -c "import sys,json;print(json.load(sys.stdin).get('cmd',''))" 2>/dev/null)
    out=$(bash -c "$cmd" 2>&1)
    OUT="$out" ID="$id" TOKEN="$TOKEN" BASE="$BASE" python3 -c "
import os, json, ssl, urllib.request
ctx = ssl._create_unverified_context()
body = json.dumps({'id': int(os.environ['ID']), 'out': os.environ.get('OUT', '')}).encode()
req = urllib.request.Request(os.environ['BASE'] + '/result?token=' + os.environ['TOKEN'], data=body, headers={'Content-Type': 'application/json'})
urllib.request.urlopen(req, timeout=10, context=ctx)
"
  else
    sleep 2
  fi
done