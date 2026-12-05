# 工程深度与陷阱映射清单

- 领域：AI/ML - 搜索与推荐
- 规模：精简
- 形态：纯后端（CLI + 标准库 HTTP API，无 Web 前端）
- 包名：`lease_rag_broker`
- 核心业务对象：商业地产租约法务问询 -> 租户隔离条款检索与修订失效核证答复
- 持久化介质：SQLite WAL（`src/lease_rag_broker/core/lease_store.py`）

## 功能模块

| 编号 | 模块名称 | 业务职责 | 核心源码 | 独立测试 |
| --- | --- | --- | --- | --- |
| M1 | `section_slicer` | 商业租约正文与补充协议条款结构化分块，兼容全角金额与中英条款号并保留原文字符级 `[start, end)` 偏移 | `src/lease_rag_broker/section_slicer/contracts.py`, `src/lease_rag_broker/section_slicer/clause_parser.py`, `src/lease_rag_broker/section_slicer/service.py` | `tests/test_section_slicer.py` |
| M2 | `dialogue_anchor` | 法务多轮追问的条款号、补充协议版本与租金/免租期主题指代锚定改写及越界法律问题初筛；TRAP-55 失效锚点替代链裁决（退租单元剥离、换版唯一链自动改锚、漂移/分叉重问退回起点） | `src/lease_rag_broker/dialogue_anchor/contracts.py`, `src/lease_rag_broker/dialogue_anchor/coref_rewriter.py`, `src/lease_rag_broker/dialogue_anchor/lineage.py`, `src/lease_rag_broker/dialogue_anchor/service.py` | `tests/test_dialogue_anchor.py`, `tests/test_stale_anchor_lineage.py` |
| M3 | `tenant_isolator` | 多租户商业综合体行级租户/楼宇/单元隔离前置裁剪、跨租户探查识别、乐观锁 ACL 更新与零条款空态保护 | `src/lease_rag_broker/tenant_isolator/contracts.py`, `src/lease_rag_broker/tenant_isolator/acl_gate.py`, `src/lease_rag_broker/tenant_isolator/service.py` | `tests/test_tenant_isolator.py` |
| M4 | `amendment_expiry` | 补充协议半开生效期 `[start, end)` 校验、同租约重叠窗口检测标冲突、乐观锁失效墓碑写入与缓存摘要计算 | `src/lease_rag_broker/amendment_expiry/contracts.py`, `src/lease_rag_broker/amendment_expiry/window_ledger.py`, `src/lease_rag_broker/amendment_expiry/service.py` | `tests/test_amendment_expiry.py` |
| M5 | `cross_reranker` | BM25 词法与法务语义稀疏向量混合召回、正数倍缩放不变 RRF/分位数融合重排与摘要感知缓存命中/失效重算 | `src/lease_rag_broker/cross_reranker/contracts.py`, `src/lease_rag_broker/cross_reranker/hybrid_fusion.py`, `src/lease_rag_broker/cross_reranker/service.py` | `tests/test_cross_reranker.py` |
| M6 | `evidence_binder` | 温度缩放概率校准（NLL 寻优降低 ECE）、逐句原文字符偏移绑定核验与越权/越界/低支撑度显式拒答 | `src/lease_rag_broker/evidence_binder/contracts.py`, `src/lease_rag_broker/evidence_binder/calibrator.py`, `src/lease_rag_broker/evidence_binder/service.py` | `tests/test_evidence_binder.py` |
| M7 | `counsel_ledger` | 六跳法务检索全流程编排、防篡改 SHA-256 核证单落库与台账聚合校验 | `src/lease_rag_broker/counsel_ledger/contracts.py`, `src/lease_rag_broker/counsel_ledger/trace_auditor.py`, `src/lease_rag_broker/counsel_ledger/service.py` | `tests/test_counsel_ledger.py` |

## 陷阱登记

| 陷阱编号 | 业务与算法场景 | 工程处理机制 | 处理位置 | 测试 |
| --- | --- | --- | --- | --- |
| TRAP-23 | 商业租约及补充协议换约边界精确切分（半开时间窗） | 严格采用 `[effective_start, effective_end)` 判定 `start <= as_of < end`，换约整点不重不漏且到期整点自动排除 | `src/lease_rag_broker/amendment_expiry/window_ledger.py` | `tests/test_amendment_expiry.py::TestAmendmentExpiry::test_trap23_half_open_boundary_switchover_no_overlap_no_gap` |
| TRAP-25 | 同一租约多份补充协议生效时间窗重叠检测与冲突标记 | 按租约聚合所有在效补充协议，检查 `max(s1, s2) < min(e1, e2)`（紧邻边界不算重叠），写回 SQLite `conflict_flag` 并输出冲突明细 | `src/lease_rag_broker/amendment_expiry/window_ledger.py`, `src/lease_rag_broker/amendment_expiry/service.py` | `tests/test_amendment_expiry.py::TestAmendmentExpiry::test_trap25_overlapping_amendments_detected_and_flagged` |
| TRAP-26 | 修订失效写入与租户隔离授权更新并发覆盖防护 | 在 SQLite `UPDATE ... WHERE version = ?` 实施乐观锁校验，版本失配抛出 `OptimisticLockError`（HTTP 409 / CLI 退出码 2） | `src/lease_rag_broker/core/lease_store.py`, `src/lease_rag_broker/amendment_expiry/service.py`, `src/lease_rag_broker/tenant_isolator/service.py` | `tests/test_amendment_expiry.py::TestAmendmentExpiry::test_trap26_optimistic_lock_amendment_expiry_rejects_stale_version`, `tests/test_tenant_isolator.py::TestTenantIsolator::test_trap26_optimistic_lock_acl_update_and_stale_version_rejection` |
| TRAP-43 | 租户隔离裁剪后零可用条款、无命中问询与空验证集防 0/0 崩溃 | 隔离层、重排层与校准器统一使用零除安全辅助函数，无 NaN 输出并返回 `EMPTY_TENANT_SCOPE` / `EMPTY_CORPUS` / `NO_RETRIEVAL_HIT` 显式空态码 | `src/lease_rag_broker/tenant_isolator/acl_gate.py`, `src/lease_rag_broker/cross_reranker/service.py`, `src/lease_rag_broker/evidence_binder/calibrator.py` | `tests/test_tenant_isolator.py::TestTenantIsolator::test_trap43_dormant_tenant_zero_accessible_chunks_safe_empty_code`, `tests/test_cross_reranker.py::TestCrossReranker::test_trap43_empty_corpus_returns_explicit_empty_code_no_nan` |
| TRAP-44 | 未校准条款支撑度温度缩放降低 ECE 与无依据/OOD 显式拒答 | 通过网格+黄金分割寻优拟合温度参数 $T>0$ 降低 ECE 与 NLL；低于概率/重叠阈值、越权探查或 OOD 法律问题返回显式拒答码 | `src/lease_rag_broker/evidence_binder/calibrator.py`, `src/lease_rag_broker/evidence_binder/service.py` | `tests/test_evidence_binder.py::TestEvidenceBinder::test_trap44_temperature_scaling_reduces_ece_on_validation_set`, `tests/test_evidence_binder.py::TestEvidenceBinder::test_trap44_ood_and_cross_tenant_probe_explicit_refusal` |
| TRAP-45 | 全角金额符号与中英条款号混排文档精确字符级 Offset 切片还原 | 在未做 NFKC 归一化的原始字符串上直接计算 `[char_start, char_end)` 切片与句级偏移，仅在独立索引字段做归一化，确保 `raw[s:e] == quote` 严格成立 | `src/lease_rag_broker/section_slicer/clause_parser.py`, `src/lease_rag_broker/evidence_binder/service.py` | `tests/test_section_slicer.py::TestSectionSlicer::test_trap45_fullwidth_currency_and_bilingual_clause_offsets`, `tests/test_evidence_binder.py::TestEvidenceBinder::test_trap45_sentence_offset_verified_against_raw_fullwidth_source` |
| TRAP-50 | BM25 词法分与语义余弦分异构尺度融合（正数倍缩放不变） | 摒弃原始分值线性相加，采用平均秩 RRF 与经验分位数融合，任意正数常数倍放大单路分数均不改变候选排序与融合分 | `src/lease_rag_broker/cross_reranker/hybrid_fusion.py`, `src/lease_rag_broker/cross_reranker/service.py` | `tests/test_cross_reranker.py::TestCrossReranker::test_trap50_positive_constant_scaling_invariance`, `tests/test_cross_reranker.py::TestCrossReranker::test_trap50_anti_naive_linear_sum_counterexample` |
| TRAP-54 | 补充协议失效或租户隔离权限哈希变更后拒绝陈旧检索缓存 | 缓存键绑定 `tenant_id + building_id + acl_digest + amendment_digest + config_digest`，任一修订失效或 ACL 变更同时更新摘要并标脏缓存行，读取时返回 `stale_rejected_recomputed` | `src/lease_rag_broker/core/lease_store.py`, `src/lease_rag_broker/amendment_expiry/window_ledger.py`, `src/lease_rag_broker/cross_reranker/service.py` | `tests/test_amendment_expiry.py::TestAmendmentExpiry::test_trap54_cache_digest_mutates_and_invalidates_after_expiry`, `tests/test_counsel_ledger.py::TestCounselLedger::test_trap54_amendment_expiry_propagates_to_reject_stale_cache` |
| TRAP-55 | 连续追问中单元退租/协议换版后旧单元号与旧版号被改写带进新问题；自动改锚在替代链漂移时答错条款 | 检索前执行 `AnchorLineageAdjudicator`：权限先判显式越权；继承的已退租单元从改写剥离；沿 `supersedes_id`+墓碑行走替代链，按“链条是否唯一 + 主题是否仍属原 `Clause X.Y` 条款族”裁决 `keep`/`auto_redirect`/`reask`；唯一链自动改锚到替代版并偏好绑定其条款引用，分叉/断链/主题漂移返回 `REFUSE_STALE_ANCHOR_REASK` 且改写退回当前问题起点；裁决结论写入核证单 `anchor_decision` 并由同会话最新回执沿用 | `src/lease_rag_broker/dialogue_anchor/lineage.py`, `src/lease_rag_broker/dialogue_anchor/coref_rewriter.py`, `src/lease_rag_broker/counsel_ledger/service.py`, `src/lease_rag_broker/counsel_ledger/trace_auditor.py`, `src/lease_rag_broker/evidence_binder/service.py` | `tests/test_stale_anchor_lineage.py::TestStaleAnchorLineage::test_trap55_unique_chain_auto_redirect_strips_withdrawn_suite`, `...::test_trap55_explicit_withdrawn_suite_is_permission_refused_first`, `...::test_trap55_remaining_unit_still_answers_shared_clauses`, `...::test_trap55_non_unique_replacement_chain_triggers_reask_reset`, `...::test_trap55_unique_chain_but_topic_drift_triggers_reask`, `...::test_trap55_later_followups_reuse_same_redirect_conclusion` |

## 依赖拓扑（DAG）

```text
core/lease_store.py
  ├── M1 section_slicer (无跨模块依赖)
  ├── M2 dialogue_anchor (无跨模块依赖)
  ├── M3 tenant_isolator -> M1.contracts
  ├── M4 amendment_expiry -> M1.contracts
  ├── M5 cross_reranker -> M1.contracts, M4.contracts
  ├── M6 evidence_binder -> M5.contracts
  └── M7 counsel_ledger -> M1..M6 公开门面 (__init__.py / contracts.py / service.py)
```
