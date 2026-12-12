# -*- coding: utf-8 -*-
"""轻量控制通道：昇腾端 agent 轮询取命令、回传结果。

仅监听 127.0.0.1:9000，经 nginx `/agent/` 反代对外暴露。
接口（均需 token，可用 X-Token 头或 ?token= 参数）：
  GET  /next        -> 取下一条待执行命令 {"id":N,"cmd":"..."}（无则 {"id":0,"cmd":""}）
  POST /result      -> 回传执行结果 {"id":N,"out":"..."}
  POST /push        -> 我投递命令 {"cmd":"..."} -> {"id":N}
  GET  /results     -> 我取回所有结果（取回后清空）
  GET  /health      -> 健康检查
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

TOKEN = os.environ.get("AGENT_TOKEN", "change_me")
_lock = threading.Lock()
_pending = []   # [{"id": int, "cmd": str}]
_results = []   # [{"id": int, "out": str}]
_seq = [0]


def _check(handler, query):
    t = handler.headers.get("X-Token") or (query.get("token", [""])[0])
    return t == TOKEN


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/health":
            return self._send(200, {"ok": True})
        if not _check(self, q):
            return self._send(403, {"err": "bad token"})
        if u.path == "/next":
            with _lock:
                if _pending:
                    return self._send(200, _pending.pop(0))
            return self._send(200, {"id": 0, "cmd": ""})
        if u.path == "/results":
            with _lock:
                out = list(_results)
                del _results[:]
            return self._send(200, {"results": out})
        return self._send(404, {"err": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if not _check(self, q):
            return self._send(403, {"err": "bad token"})
        b = self._body()
        if u.path == "/push":
            with _lock:
                _seq[0] += 1
                cid = _seq[0]
                _pending.append({"id": cid, "cmd": b.get("cmd", "")})
            return self._send(200, {"id": cid})
        if u.path == "/result":
            with _lock:
                _results.append({"id": b.get("id", 0), "out": b.get("out", "")})
            return self._send(200, {"ok": True})
        return self._send(404, {"err": "not found"})


if __name__ == "__main__":
    port = int(os.environ.get("AGENT_PORT", "9000"))
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()