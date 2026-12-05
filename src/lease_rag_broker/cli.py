"""Command-line interface for the commercial lease clause RAG and expiry broker."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from lease_rag_broker.amendment_expiry import ExpiryMutationRequest
from lease_rag_broker.core import LeaseStore, OptimisticLockError, load_policy_config
from lease_rag_broker.counsel_ledger import CounselLedgerService, CounselQueryRequest
from lease_rag_broker.dialogue_anchor import DialogueTurn
from lease_rag_broker.tenant_isolator import AclUpdateRequest


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_sample_dir() -> Path:
    env_dir = os.environ.get("LEASE_BROKER_SAMPLES")
    return Path(env_dir) if env_dir else _default_project_root() / "sample_data"


def _default_policy_path() -> Path:
    env_path = os.environ.get("LEASE_BROKER_POLICY")
    return Path(env_path) if env_path else _default_project_root() / "configs" / "lease_policy.json"


def _bootstrap_broker(
    db_path: str | Path,
    policy_path: Path,
    sample_dir: Path,
    seed_baseline: bool = True,
) -> tuple[LeaseStore, CounselLedgerService]:
    policy = load_policy_config(policy_path)
    store = LeaseStore(db_path)
    if seed_baseline and not store.list_all_editions():
        baseline = sample_dir / "commercial_leases_baseline.json"
        if baseline.is_file():
            store.load_baseline_dataset(baseline)
    broker = CounselLedgerService(store=store, policy=policy)
    eval_file = sample_dir / "legal_queries_eval.json"
    if eval_file.is_file():
        eval_data = json.loads(eval_file.read_text(encoding="utf-8"))
        pairs = eval_data.get("calibration_validation_pairs", [])
        if pairs:
            broker.calibrate_evidence_temperature(pairs)
    return store, broker


def run_demo(db_path: str | Path | None = None) -> dict[str, Any]:
    sample_dir = _default_sample_dir()
    policy_path = _default_policy_path()
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None:
        tmp_dir = tempfile.TemporaryDirectory(prefix="lease_broker_demo_")
        target_db = Path(tmp_dir.name) / "demo.sqlite3"
    else:
        target_db = Path(db_path)

    store, broker = _bootstrap_broker(target_db, policy_path, sample_dir, seed_baseline=True)
    try:
        eval_data = json.loads((sample_dir / "legal_queries_eval.json").read_text(encoding="utf-8"))
        rev_data = json.loads((sample_dir / "amendment_revisions_pack.json").read_text(encoding="utf-8"))
        cal_report = broker.calibrate_evidence_temperature(eval_data["calibration_validation_pairs"])

        session_outputs: list[dict[str, Any]] = []
        for sess in eval_data["dialogue_sessions"]:
            history: list[DialogueTurn] = []
            turns_out: list[dict[str, Any]] = []
            for turn in sess["turns"]:
                receipt = broker.ask(
                    CounselQueryRequest(
                        session_id=sess["session_id"],
                        turn_id=int(turn["turn_id"]),
                        tenant_id=sess["tenant_id"],
                        building_id=sess["building_id"],
                        as_of=sess["as_of"],
                        question=turn["question"],
                        history=tuple(history),
                    )
                )
                top_cit = receipt.citations[0] if receipt.citations else {}
                history.append(
                    DialogueTurn(
                        turn_id=int(turn["turn_id"]),
                        question=turn["question"],
                        answer_summary=receipt.answer_text,
                        cited_clause_no=str(top_cit.get("clause_no", "")),
                        cited_edition_id=str(top_cit.get("edition_id", "")),
                    )
                )
                turns_out.append(
                    {
                        "turn_id": turn["turn_id"],
                        "rewritten_query": receipt.rewritten_query,
                        "cache_status": receipt.cache_status,
                        "refused": receipt.refused,
                        "top_edition_id": top_cit.get("edition_id", ""),
                        "top_clause_no": top_cit.get("clause_no", ""),
                        "calibrated_prob": receipt.top_calibrated_probability,
                        "offset_verified": bool(top_cit.get("offset_verified", False)),
                    }
                )
            session_outputs.append({"session_id": sess["session_id"], "turns": turns_out})

        # Demonstrate cache hit followed by amendment expiry & stale cache rejection
        probe_req = CounselQueryRequest(
            session_id="SES-CACHE-PROP",
            turn_id=1,
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            as_of="2026-05-01T00:00:00Z",
            question="提前解约书面通知期和违约金比例是多少？",
        )
        first_hit = broker.ask(probe_req)
        cached_hit = broker.ask(probe_req)

        exp_cfg = rev_data["expiry_mutation"]
        expiry_result = broker.expire_amendment(
            ExpiryMutationRequest(
                edition_id=exp_cfg["edition_id"],
                expected_version=int(exp_cfg["expected_version"]),
                reason=exp_cfg["reason"],
                superseded_by=exp_cfg["superseded_by"],
                expired_at=exp_cfg["expired_at"],
            )
        )
        store.upsert_amendment_edition(rev_data["replacement_edition"])
        post_expiry_hit = broker.ask(probe_req)

        acl_cfg = rev_data["acl_revocation_mutation"]
        acl_result = broker.update_tenant_acl(
            AclUpdateRequest(
                tenant_id=acl_cfg["tenant_id"],
                expected_version=int(acl_cfg["expected_version"]),
                allowed_buildings=tuple(acl_cfg["allowed_buildings"]),
                allowed_suites=tuple(acl_cfg["allowed_suites"]),
                allowed_lease_ids=tuple(acl_cfg["allowed_lease_ids"]),
                reason=acl_cfg["reason"],
            )
        )
        post_acl_hit = broker.ask(probe_req)

        return {
            "mode": "demo",
            "journal_mode": store.journal_mode(),
            "calibration": cal_report.to_dict(),
            "dialogue_sessions": session_outputs,
            "version_propagation": {
                "initial_cache_status": first_hit.cache_status,
                "repeat_cache_status": cached_hit.cache_status,
                "initial_top_edition": first_hit.citations[0]["edition_id"] if first_hit.citations else "",
                "expiry_mutation": expiry_result.to_dict(),
                "post_expiry_cache_status": post_expiry_hit.cache_status,
                "post_expiry_top_edition": post_expiry_hit.citations[0]["edition_id"] if post_expiry_hit.citations else "",
                "acl_mutation": acl_result.to_dict(),
                "post_acl_cache_status": post_acl_hit.cache_status,
            },
            "ledger_summary": broker.summarize_ledger().to_dict(),
        }
    finally:
        store.close()
        if tmp_dir is not None:
            tmp_dir.cleanup()


def run_degraded(db_path: str | Path | None = None) -> dict[str, Any]:
    sample_dir = _default_sample_dir()
    policy_path = _default_policy_path()
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None:
        tmp_dir = tempfile.TemporaryDirectory(prefix="lease_broker_degraded_")
        target_db = Path(tmp_dir.name) / "degraded.sqlite3"
    else:
        target_db = Path(db_path)

    store, broker = _bootstrap_broker(target_db, policy_path, sample_dir, seed_baseline=True)
    try:
        probes_data = json.loads((sample_dir / "degraded_probes.json").read_text(encoding="utf-8"))
        rev_data = json.loads((sample_dir / "amendment_revisions_pack.json").read_text(encoding="utf-8"))

        # Inject overlapping amendment to trigger TRAP-25 detection
        store.upsert_amendment_edition(rev_data["overlapping_amendment_candidate"])
        overlaps = broker.expiry.scan_and_flag_overlaps("LEASE-A-2024-01")

        # Trigger optimistic lock conflict (TRAP-26)
        exp_cfg = rev_data["expiry_mutation"]
        broker.expire_amendment(
            ExpiryMutationRequest(
                edition_id=exp_cfg["edition_id"],
                expected_version=int(exp_cfg["expected_version"]),
                reason=exp_cfg["reason"],
                superseded_by=exp_cfg["superseded_by"],
                expired_at=exp_cfg["expired_at"],
            )
        )
        stale_cfg = rev_data["stale_optimistic_lock_mutation"]
        stale_lock_rejected = False
        stale_lock_error = ""
        try:
            broker.expire_amendment(
                ExpiryMutationRequest(
                    edition_id=stale_cfg["edition_id"],
                    expected_version=int(stale_cfg["expected_version"]),
                    reason=stale_cfg["reason"],
                    superseded_by=stale_cfg["superseded_by"],
                    expired_at=stale_cfg["expired_at"],
                )
            )
        except OptimisticLockError as exc:
            stale_lock_rejected = True
            stale_lock_error = str(exc)

        # Re-load clean baseline for deterministic probe checks
        probe_results: list[dict[str, Any]] = []
        clean_store = LeaseStore(":memory:")
        clean_store.load_baseline_dataset(sample_dir / "commercial_leases_baseline.json")
        clean_broker = CounselLedgerService(clean_store, load_policy_config(policy_path))
        eval_data = json.loads((sample_dir / "legal_queries_eval.json").read_text(encoding="utf-8"))
        clean_broker.calibrate_evidence_temperature(eval_data["calibration_validation_pairs"])
        try:
            for probe in probes_data["probes"]:
                rec = clean_broker.ask(
                    CounselQueryRequest(
                        session_id=probe["probe_id"],
                        turn_id=1,
                        tenant_id=probe["tenant_id"],
                        building_id=probe["building_id"],
                        as_of=probe["as_of"],
                        question=probe["question"],
                    )
                )
                probe_results.append(
                    {
                        "probe_id": probe["probe_id"],
                        "scenario": probe["scenario"],
                        "refused": rec.refused,
                        "refusal_code": rec.refusal_code,
                        "top_edition_id": rec.citations[0]["edition_id"] if rec.citations else "",
                        "offset_verified": bool(rec.citations[0]["offset_verified"]) if rec.citations else False,
                        "receipt_valid": clean_broker.verify_receipt_integrity(rec.trace_id),
                    }
                )
        finally:
            clean_store.close()

        return {
            "mode": "degraded",
            "overlap_conflicts_detected": [c.to_dict() for c in overlaps],
            "stale_optimistic_lock_rejected": stale_lock_rejected,
            "stale_lock_error": stale_lock_error,
            "probes": probe_results,
        }
    finally:
        store.close()
        if tmp_dir is not None:
            tmp_dir.cleanup()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lease-rag-broker",
        description="商业租约条款对话检索与租户隔离修订失效引擎 CLI",
    )
    parser.add_argument("--db", default=None, help="SQLite 数据库路径（默认使用临时或环境变量路径）")
    parser.add_argument("--policy", default=None, help="策略配置文件路径")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="运行多租户对话检索、校准与修订失效传播演示")
    sub.add_parser("degraded", help="运行脏数据与越权/越界/重叠/乐观锁冲突降级核验")

    p_ask = sub.add_parser("ask", help="执行单次法务条款问询并记录核证单")
    p_ask.add_argument("--tenant", required=True)
    p_ask.add_argument("--building", required=True)
    p_ask.add_argument("--as-of", required=True)
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--session", default="CLI-SESSION")
    p_ask.add_argument("--turn", type=int, default=1)

    p_exp = sub.add_parser("expire-amendment", help="按乐观锁版本号作废或替代补充协议")
    p_exp.add_argument("--edition-id", required=True)
    p_exp.add_argument("--expected-version", type=int, required=True)
    p_exp.add_argument("--reason", required=True)
    p_exp.add_argument("--superseded-by", default=None)
    p_exp.add_argument("--expired-at", default=None)

    p_acl = sub.add_parser("update-tenant-acl", help="按乐观锁版本号更新租户隔离授权并失效缓存")
    p_acl.add_argument("--tenant", required=True)
    p_acl.add_argument("--expected-version", type=int, required=True)
    p_acl.add_argument("--buildings", required=True, help="逗号分隔楼宇ID")
    p_acl.add_argument("--suites", required=True, help="逗号分隔单元编号")
    p_acl.add_argument("--leases", required=True, help="逗号分隔租约ID")
    p_acl.add_argument("--reason", default="cli_acl_update")

    p_led = sub.add_parser("ledger", help="查询法务核证台账及汇总指标")
    p_led.add_argument("--tenant", default=None)
    p_led.add_argument("--trace-id", default=None)
    p_led.add_argument("--limit", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    policy_path = Path(args.policy) if args.policy else _default_policy_path()
    sample_dir = _default_sample_dir()

    if args.command == "demo":
        print(json.dumps(run_demo(args.db), ensure_ascii=False, indent=2))
        return 0
    if args.command == "degraded":
        print(json.dumps(run_degraded(args.db), ensure_ascii=False, indent=2))
        return 0

    db_target = args.db or os.environ.get("LEASE_BROKER_DB") or ":memory:"
    store, broker = _bootstrap_broker(db_target, policy_path, sample_dir, seed_baseline=True)
    try:
        if args.command == "ask":
            rec = broker.ask(
                CounselQueryRequest(
                    session_id=args.session,
                    turn_id=args.turn,
                    tenant_id=args.tenant,
                    building_id=args.building,
                    as_of=args.as_of,
                    question=args.question,
                )
            )
            print(json.dumps(rec.to_dict(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "expire-amendment":
            try:
                res = broker.expire_amendment(
                    ExpiryMutationRequest(
                        edition_id=args.edition_id,
                        expected_version=args.expected_version,
                        reason=args.reason,
                        superseded_by=args.superseded_by,
                        expired_at=args.expired_at,
                    )
                )
            except (OptimisticLockError, KeyError) as exc:
                print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
                return 2
            print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "update-tenant-acl":
            buildings = tuple(x.strip() for x in args.buildings.split(",") if x.strip())
            suites = tuple(x.strip() for x in args.suites.split(",") if x.strip())
            leases = tuple(x.strip() for x in args.leases.split(",") if x.strip())
            try:
                res = broker.update_tenant_acl(
                    AclUpdateRequest(
                        tenant_id=args.tenant,
                        expected_version=args.expected_version,
                        allowed_buildings=buildings,
                        allowed_suites=suites,
                        allowed_lease_ids=leases,
                        reason=args.reason,
                    )
                )
            except (OptimisticLockError, KeyError) as exc:
                print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
                return 2
            print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "ledger":
            if args.trace_id:
                rec = broker.get_receipt(args.trace_id)
                if rec is None:
                    print(json.dumps({"error": f"Receipt not found: {args.trace_id}"}, ensure_ascii=False))
                    return 1
                print(json.dumps(rec, ensure_ascii=False, indent=2))
                return 0
            payload = {
                "summary": broker.summarize_ledger(tenant_id=args.tenant, limit=args.limit).to_dict(),
                "receipts": broker.list_receipts(tenant_id=args.tenant, limit=args.limit),
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
