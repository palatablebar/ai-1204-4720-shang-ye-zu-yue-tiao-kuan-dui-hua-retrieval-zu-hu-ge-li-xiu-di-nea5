# 商业租约条款检索与修订失效核证引擎契约规范 (`SPEC.md`)

## 1. 系统边界与数据流

系统面向商业综合体租约法务问询，输入为租户身份、楼宇标识、核查时间点（UTC ISO-8601）与多轮法务问题，输出为带精确字符偏移引文与防篡改哈希的 `CounselReceipt` 核证单。所有跨模块状态通过 `src/lease_rag_broker/core/lease_store.py` 管理的 SQLite WAL 数据库持久化传播。

```text
[CLI / HTTP API]
       │
       ▼
M7 counsel_ledger (编排与核证台账)
  ├─ 1. M1 section_slicer      ──▶ 原文字符级 [char_start, char_end) 分块与金额抽取
  ├─ 2. M2 dialogue_anchor     ──▶ 多轮条款/版本/主题指代改写 + OOD 初筛
  ├─ 3. M3 tenant_isolator     ──▶ 行级租户/楼宇/单元隔离裁剪 + acl_digest
  ├─ 4. M4 amendment_expiry    ──▶ 半开时间窗 [start, end) + 重叠检测 + amendment_digest
  ├─ 5. M5 cross_reranker      ──▶ 摘要缓存查验 + BM25/语义稀疏 RRF+分位数融合
  └─ 6. M6 evidence_binder     ──▶ 温度缩放概率校准 + 逐句偏移核验 + 显式拒答门控
```

## 2. SQLite WAL 表结构

| 表名 | 主键 | 核心字段与语义 |
| --- | --- | --- |
| `lease_agreements` | `lease_id` | 租约归属 `tenant_id`, `building_id`, `suite_no`, `title` |
| `amendment_editions` | `edition_id` | 主合同/补充协议正文 `raw_text`, `effective_start`, `effective_end`, `status`, 乐观锁 `version`, `supersedes_id`, `content_sha256`, `conflict_flag` |
| `tenant_acl_grants` | `tenant_id` | 授权范围 `allowed_buildings_json`, `allowed_suites_json`, `allowed_lease_ids_json`, 乐观锁 `version`, `policy_digest` |
| `amendment_tombstones` | `tombstone_id` | 修订失效审计墓碑：`edition_id`, `previous_version`, `new_version`, `superseded_by`, `reason`, `expired_at` |
| `retrieval_cache` | `query_slot_key` | 缓存槽与版本摘要键 `cache_digest_key`, `acl_digest`, `amendment_digest`, `config_digest`, `invalidated`, `payload_json` |
| `counsel_receipts` | `trace_id` | 多跳核证单：`session_id`, `tenant_id`, `as_of`, `cache_status`, `refused`, `refusal_code`, `receipt_hash`, `payload_json` |

## 3. 空态码、拒答码与错误码契约

| 分类 | 编码 | 触发条件 |
| --- | --- | --- |
| 隔离空态码 | `EMPTY_TENANT_SCOPE` | 租户无授权记录、授权列表为空或请求的楼宇不在授权范围 |
| 生效窗空态码 | `NO_ACTIVE_AMENDMENT_EDITION` | 查询时间点 `as_of` 不落入任何在效主合同或补充协议的 `[start, end)` |
| 检索空态码 | `EMPTY_CORPUS` / `NO_RETRIEVAL_HIT` | 隔离与生效窗过滤后语料为空，或所有候选的词法与语义得分均低于阈值 |
| 显式拒答码 | `REFUSE_TENANT_FORBIDDEN` | 租户/楼宇授权缺失导致零可用条款 |
| 显式拒答码 | `REFUSE_OOD_LEGAL_SCOPE` | 问题涉及刑事责任、逃税、加密资产等超出商业租约条款依据的法律领域 |
| 显式拒答码 | `REFUSE_NO_ACTIVE_EDITION` | 查询时间点无处于生效期的合同版本 |
| 显式拒答码 | `REFUSE_INSUFFICIENT_EVIDENCE` | 校准后支撑概率不足、跨租户探查命中、句级重叠不足或字符偏移校验失败 |
| 并发冲突码 | `OPTIMISTIC_LOCK_CONFLICT` | HTTP 409 / CLI 退出码 2：提交的 `expected_version` 与数据库当前 `version` 不一致 |

## 4. HTTP API 路由契约

服务默认监听容器 `0.0.0.0:8000`（`compose.yaml` 映射宿主机 `18220:8000`），所有端点通过 `dispatch_request` 统一路由并返回 UTF-8 JSON：

- `GET /healthz`：返回服务状态、SQLite `journal_mode`、已加载条款版本数量与 UTC 时间戳。
- `GET /routes`：返回全部已注册诊断与业务 API 路由清单。
- `POST /api/ask`：输入 `tenant_id`, `building_id`, `as_of`, `question` 及可选 `history`, `session_id`, `turn_id`, `top_k`，返回完整 `CounselReceipt`。
- `POST /api/leases/ingest`：写入或更新租约与补充协议版本，并实时返回该租约的生效窗重叠冲突清单。
- `POST /api/amendments/expire`：按 `expected_version` 乐观锁作废/替代补充协议并失效相关检索缓存；版本冲突返回 HTTP 409。
- `POST /api/acl/update`：按 `expected_version` 乐观锁更新租户楼宇/单元/租约授权并刷新 `policy_digest`；版本冲突返回 HTTP 409。
- `GET /api/ledger`：支持 `tenant_id` 与 `limit` 查询参数，返回 `summary` 聚合统计与 `receipts` 列表。
- `GET /api/ledger/<trace_id>`：返回单条核证单及 `integrity_verified` SHA-256 防篡改校验结果。

## 5. 策略配置 (`configs/lease_policy.json`)

策略文件控制分块长度上限、多轮历史窗口、BM25 参数 (`k1`, `b`)、RRF/分位数融合权重、默认温度系数、ECE 分桶数与拒答支持概率阈值；策略文件整体哈希作为 `config_digest` 纳入检索缓存键，配置变更自动触发重算。
