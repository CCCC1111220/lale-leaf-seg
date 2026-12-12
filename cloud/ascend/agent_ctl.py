# -*- coding: utf-8 -*-
"""通过 flex 443 控制通道，向昇腾 agent 下发命令 / 取结果。

用法：
  python agent_ctl.py push "@cmd.txt"   # 从文件读命令下发
  python agent_ctl.py push "echo hi"    # 直接下发
  python agent_ctl.py results           # 取回结果（取后清空）
  python agent_ctl.py wait 40           # 等待最多 40 次*2s 直到有结果
"""
import json
import os
import ssl
import sys
import time
import urllib.request

BASE = os.environ.get("AGENT_BASE", "https://your-ecs-eip/agent")
TOKEN = os.environ.get("AGENT_TOKEN", "change_me")
CTX = ssl._create_unverified_context()


def _req(path, data=None):
    sep = "&" if "?" in path else "?"
    url = BASE + path + sep + "token=" + TOKEN
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    return urllib.request.urlopen(req, timeout=20, context=CTX).read().decode()


def push(cmd):
    return _req("/push", json.dumps({"cmd": cmd}).encode("utf-8"))


def results():
    return _req("/results")


def wait(n=40):
    for _ in range(n):
        r = json.loads(results())
        if r.get("results"):
            return r["results"]
        time.sleep(2)
    return []


if __name__ == "__main__":
    act = sys.argv[1]
    if act == "push":
        arg = sys.argv[2]
        cmd = open(arg[1:], encoding="utf-8").read() if arg.startswith("@") else arg
        print("PUSH:", push(cmd))
    elif act == "results":
        print(results())
    elif act == "wait":
        res = wait(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
        print(json.dumps(res, ensure_ascii=False, indent=2))