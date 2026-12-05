> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 商业租约条款对话检索与租户隔离修订失效引擎 (`lease_rag_broker`)

面向商业综合体多租户租约法务问询场景的纯 Python 3.11 标准库检索与核证引擎。系统将商业地产主租约与历次补充协议按字符级偏移精确切块，在检索前执行行级租户与楼宇隔离裁剪、半开时间窗生效期校验及重叠冲突检测，再通过尺度不变的 BM25 与法务语义稀疏向量混合重排、温度缩放概率校准与逐句原文偏移绑定，输出带防篡改摘要的法务核证答复单；对越权探查、无依据或越界法律问题执行显式拒答。

## 核心能力与架构

- **纯标准库零第三方依赖**：仅依赖 Python 3.11 标准库（`sqlite3`、`http.server`、`argparse`、`math`、`unicodedata`、`hashlib` 等），支持 Apple Silicon (arm64) 与 x86_64 跨架构秒级运行与容器部署。
- **7 个物理独立业务子包（严格 DAG 无环）**：
  1. `section_slicer`：主合同与补充协议条款结构化切分，兼容全角金额符号（`￥１２８，５００．００` / `＄２８，４００．００`）与中英混排条款号，保留原文精确 `[char_start, char_end)` 偏移。
  2. `dialogue_anchor`：多轮法务追问中的补充协议、条款号与主题指代消解及越界法律问题初筛；对单元退租/协议换版后的失效锚点执行替代链唯一性与条款主题延续裁决（TRAP-55），唯一链自动改锚到替代版、漂移或分叉则退回起点要求重问，并随核证单在后续追问沿用同一结论。
  3. `tenant_isolator`：基于 SQLite ACL 授权表的行级租户/楼宇/单元前置隔离裁剪，零可用条款安全返回显式空态码。
  4. `amendment_expiry`：半开生效窗 `[effective_start, effective_end)` 边界判定、同租约多补充协议生效窗重叠检测、乐观锁失效墓碑写入与缓存摘要传播。
  5. `cross_reranker`：BM25 词法通道与法务概念稀疏向量余弦通道混合召回，采用 RRF 与经验分位数融合实现正数倍缩放不变排序，并接入摘要感知 SQLite 缓存。
  6. `evidence_binder`：NLL 最小化温度缩放概率校准（降低 ECE）、逐句原文字符偏移核验及显式拒答门控。
  7. `counsel_ledger`：6 跳多阶段执行追踪、防篡改 SHA-256 核证单持久化与台账汇总。
- **SQLite WAL 跨模块状态传播**：修订失效或租户隔离权限变更均通过乐观锁版本号提交至 `src/lease_rag_broker/core/lease_store.py`，立即使陈旧检索缓存失效并在下游重算。

## 快速开始

### 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行演示与脏数据降级验证

```bash
# 多租户对话检索、温度校准与修订失效/ACL变更缓存传播演示
PYTHONPATH=src python3 -m lease_rag_broker.cli demo

# 跨租户越权、空授权租户、越界刑事问题、重叠补充协议与乐观锁冲突核验
PYTHONPATH=src python3 -m lease_rag_broker.cli degraded
```

### 常用 CLI 子命令

```bash
# 单次法务问询（可指定持久化 SQLite 路径）
PYTHONPATH=src python3 -m lease_rag_broker.cli --db data/lease.sqlite3 ask \
  --tenant TENANT-AURORA --building TOWER-A --as-of 2026-02-01T00:00:00Z \
  --question "提前解约通知期和违约金比例是多少？"

# 乐观锁作废补充协议
PYTHONPATH=src python3 -m lease_rag_broker.cli --db data/lease.sqlite3 expire-amendment \
  --edition-id ED-A-AMD-2026 --expected-version 1 --reason "签署2026修订二版"

# 乐观锁更新租户隔离授权
PYTHONPATH=src python3 -m lease_rag_broker.cli --db data/lease.sqlite3 update-tenant-acl \
  --tenant TENANT-AURORA --expected-version 1 \
  --buildings TOWER-A --suites A-1801 --leases LEASE-A-2024-01

# 查询核证台账与汇总指标
PYTHONPATH=src python3 -m lease_rag_broker.cli --db data/lease.sqlite3 ledger --tenant TENANT-AURORA
```

### 启动 HTTP 服务与 Docker 部署

```bash
# 本地启动标准库多线程 HTTP 服务
PYTHONPATH=src python3 -m lease_rag_broker.server --host 127.0.0.1 --port 8000

# 容器编排（宿主机 18220 映射容器 8000）
docker compose up --build
curl -s http://127.0.0.1:18220/healthz
curl -s http://127.0.0.1:18220/routes
```

## 文档索引

- 深度架构与陷阱映射：`docs/DEPTH.md`
- 数据契约、SQLite 表结构与 API 规范：`docs/SPEC.md`
- 策略配置：`configs/lease_policy.json`
