# 云端与昇腾部署（华为云 CodeArts + Flexus ECS + 昇腾 310P）

烟叶病害巡检机器人的**云端侧代码**：华为云 CodeArts 代码智能体生成的 Flask 看板、一键部署脚本，以及「Flexus ECS ⇄ 内网昇腾 310P」的反向轮询控制通道与 pyACL 推理。

模型本身在仓库根目录（[`../src`](../src)、[`../weights/tobacco.onnx`](../weights)），这里只放**部署与云端推理**部分。

> 第十一届华为 ICT 大赛创新赛 · 赛题 1「基于华为云产品打造 AI 创新应用」
> 队伍：福建农林大学 · 智农慧眼

![三端总体架构](figures/arch.png)

## 三端分工

| 端 | 角色 | 关键件 |
|---|---|---|
| 端侧 Jetson Orin NX | 本地识别、导航、定量喷药，断网可独立作业 | LALE ONNX + TensorRT，6 / 12 / 18 mL 三档脉冲 |
| 云端 华为云 Flexus ECS | 公网看板、记录入库、模型在线推理 | Nginx 443/8080 + Flask/Gunicorn + MySQL + Redis + systemd |
| 智端 昇腾 310P（AI 开发者空间内网） | 强算力推理，与云端共用同一模型 | CANN 9.1 + atc（onnx→om）+ pyACL |

昇腾所在容器**只允许出网 443、网关禁转发**，无法被直连；因此由 ECS 做公网中转，昇腾侧 agent 每 2 s 反向轮询取命令、执行、回传结果（`ascend/agent.sh` ⇄ `ascend/control_server.py`），形成可控闭环。

## 目录

```
cloud/
├─ flexus/                  云端 Flexus ECS 上的看板应用（CodeArts 生成 + 人工修订）
│  ├─ app.py                 Flask 应用：7 个页面 + 7 个 REST 接口
│  ├─ config.py              全部配置走环境变量，无硬编码
│  ├─ db.py                 MySQL 访问（pymysql 参数化，防注入）
│  ├─ infer.py              ONNX Runtime 推理封装（模块级加载、argmax、病斑占比）
│  ├─ init_db.sql           四张表：地块 / 巡检记录 / 设备 / 事件
│  ├─ deploy.sh             一键幂等部署（10 步：依赖 → 内存限额 → 建库 → venv → swap → nginx → systemd）
│  ├─ setup_infra.sh        只装 MySQL + Redis 的最小脚本
│  ├─ nginx.conf            8080/443 反代 + /agent、/files、/drop 三条专用路由
│  ├─ leafbot.service       systemd 守护（开机自启、崩溃重启）
│  ├─ .env.example          环境变量模板（数据库口令等一律走这里）
│  ├─ templates/ static/    总览 / 记录 / 热力图 / 上传 / 实时画面 / 设备 / 监控
│  └─ tests/                自测脚本（db、infer、接口、页面）
├─ ascend/                  昇腾 310P 侧
│  ├─ infer_310p.py         pyACL 推理（CANN 9.1 的 create_data_buffer 两参、rt.malloc 绑定）
│  ├─ agent.sh              端侧 agent：只出站 443，每 2 s 轮询命令
│  ├─ control_server.py     云端命令队列 / 结果回收（仅监听 127.0.0.1:9000）
│  ├─ agent_ctl.py          人工下发命令 / 取回结果的小工具
│  ├─ deploy_agent.sh       把 control_server 装成 systemd 服务并自测
│  ├─ sitecustomize.py      CANN 9.1 + numpy 1.26 的 np.long/ulong 别名补丁
│  └─ atc_convert.sh        onnx → om 的 atc 命令
└─ figures/arch.png         三端架构图
```

## 云端：部署到 Flexus ECS

Ubuntu 24.04、2 核 4G 的最小机型即可跑起来（实测公网 8080 可访问，重启自恢复）。

```bash
# 1) 上传代码到 /opt/leafbot
scp -r cloud/flexus/* root@<your-ecs-eip>:/opt/leafbot/

# 2) 填环境变量（数据库口令、模型路径等）
scp cloud/flexus/.env.example root@<your-ecs-eip>:/opt/leafbot/.env
#    编辑 .env：DB_PASS / SECRET_KEY 改成自己的值

# 3) 模型（从本仓库根目录取，不要重复提交二进制）
scp weights/tobacco.onnx root@<your-ecs-eip>:/opt/leafbot/models/tobacco.onnx

# 4) 一键部署（幂等，可重复执行）
ssh root@<your-ecs-eip> "DB_PASS='<your-pass>' bash /opt/leafbot/deploy.sh"
```

脚本做的事：装 nginx / MySQL / Redis → 针对 2 核 4G 做内存限额（`innodb_buffer_pool_size=256M`、`performance_schema=OFF`、Redis `maxmemory 256mb` + LRU）→ 建库建表 → venv 装依赖（走华为云 pypi 镜像）→ 2G swap 防 OOM → nginx 8080 反代 5000 → systemd 开机自启。

### 接口

| 类型 | 路由 |
|---|---|
| 页面 | `/` 总览 · `/records` 巡检记录 · `/map` 病害热力图 · `/upload` 上传测试 · `/monitor` 实时画面 · `/devices` 设备状态 |
| 接口 | `GET /api/health` · `POST /api/upload`（上传→推理→入库闭环）· `POST /api/sync_batch`（端侧批量同步）· `GET /api/records` · `GET /api/stats` · `GET /api/map` · `GET /api/live` |

## 昇腾 310P：把内网算力接进云端

```bash
# 1) onnx → om（CANN 9.1，310P3）
bash ascend/atc_convert.sh          # 产出 tobacco_310p.om（约 4.6 MB）

# 2) 单卡跑一次，看耗时
python ascend/infer_310p.py

# 3) 在 ECS 起命令通道，把 agent 装到昇腾容器
bash ascend/deploy_agent.sh         # 需先 export AGENT_TOKEN
#    昇腾侧：export AGENT_TOKEN=... AGENT_BASE=https://<your-ecs-eip>/agent
#            nohup bash ascend/agent.sh &
```

### 实测（一张 512×512 烟叶图）

| 位置 | 单帧 | 说明 |
|---|---|---|
| 昇腾 310P3（om + pyACL） | **3.11 ms** | 含前后处理，warmup 5、N=100 |
| 昇腾 310P3（纯 NPU 推理） | 1.676 ms | N=200，只计 `acl.mdl.execute` |
| 云端 Flexus CPU（onnxruntime） | 66 ~ 82 ms | 2 核 4G |
| 端侧 Jetson Orin NX（TensorRT FP16） | 约 27 ms | 与云端同一模型 |

即：单帧比 Jetson 端侧快约 9 倍、比云端 CPU 快约 21~26 倍；om 一次转换长期复用，换模型只需重跑 atc。

## 安全说明（重要）

仓库里**不含任何真实凭据**：数据库口令、`AGENT_TOKEN`、ECS 公网 IP 全部换成环境变量或 `<your-ecs-eip>` 占位符。部署时请：

- `DB_PASS` / `SECRET_KEY` 用强口令，写在 `/opt/leafbot/.env`，不要提交；
- `AGENT_TOKEN` 用随机串（例如 `openssl rand -hex 16`），两端保持一致；
- 443 用自签证书时 `agent.sh` 走 `curl -k`，生产环境请换成受信证书；
- 控制通道只监听 `127.0.0.1:9000`，对外只经 nginx 的 `/agent/`，并且必须先过 token。

## License

MIT，与仓库根目录一致。
