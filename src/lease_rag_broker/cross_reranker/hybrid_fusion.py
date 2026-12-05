"""BM25 lexical scoring, legal semantic sparse cosine, and scale-invariant RRF/quantile fusion."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from lease_rag_broker.section_slicer.contracts import ClauseChunk

ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")

LEGAL_CONCEPT_AXES: dict[str, tuple[str, ...]] = {
    "base_rent": ("基准月租金", "月租金", "租金", "保底", "月基准租金", "rent"),
    "rent_escalation": ("递增", "上调", "顺延", "回调", "阶梯", "优惠", "减免"),
    "turnover_rent": ("抽成", "销售额", "营业额", "pos", "销售月报", "审计"),
    "rent_free": ("免租", "装修期", "免租期", "追加", "延长", "fit-out"),
    "security_deposit": ("保证金", "押金", "没收", "扣除", "退还"),
    "early_termination": ("提前解约", "提前退租", "单方提前", "解约", "退租", "锁定期"),
    "notice_period": ("通知期", "书面通知", "提前", "缩短", "恢复为"),
    "liquidated_damages": ("违约金", "比例", "剩余租期"),
    "hvac_overtime": ("空调", "加时费", "封顶", "晚间", "每小时"),
    "cam_and_utilities": ("物业管理费", "水电", "能耗费", "专项维保费", "维保费"),
    "renewal_option": ("续租", "优先续租", "选择权", "届满前"),
    "sublease_control": ("转租", "分租", "借用", "股权变更", "控股", "视同转让"),
    "premises_spec": ("面积", "单元", "商铺", "业态", "餐饮", "酒吧", "轻奢"),
    "lab_engineering": ("实验室", "排风", "管井", "楼板荷载", "bsl", "无害化", "清场"),
    "fx_currency": ("美元", "央行中间价", "折算", "usd", "$"),
    "amendment_lifecycle": ("补充条款", "补充协议", "修订", "生效", "失效", "2025", "2026"),
}

LEGAL_DOMAIN_WORDS = (
    "基准月租金", "月租金", "营业额", "抽成", "保底", "销售额", "免租期", "免租装修期",
    "装修期", "空调加时费", "加时费", "月度封顶", "物业管理费", "租赁保证金", "保证金",
    "押金", "提前解约", "提前退租", "违约金", "通知期", "锁定期", "优先续租", "选择权",
    "转租", "股权变更", "排风系统", "维保费", "实验室", "美元", "补充协议", "递增", "顺延",
)


def tokenize_legal_text(text: str) -> list[str]:
    """Mixed Chinese bigram + legal compound + ASCII/numeric tokenizer."""
    norm = unicodedata.normalize("NFKC", text or "").lower()
    tokens: list[str] = []
    for word in LEGAL_DOMAIN_WORDS:
        if word in norm:
            tokens.append(word)
    for asc in ASCII_TOKEN_RE.findall(norm):
        if len(asc) >= 2 or asc.isdigit():
            tokens.append(asc)
    for seq in CJK_SEQ_RE.findall(norm):
        if len(seq) == 1:
            tokens.append(seq)
            continue
        for idx in range(len(seq) - 1):
            tokens.append(seq[idx : idx + 2])
    return tokens


def compute_bm25_scores(
    query_tokens: list[str],
    doc_tokens_list: list[list[str]],
    k1: float = 1.4,
    b: float = 0.72,
) -> list[float]:
    """Compute Okapi BM25 scores over the isolated document corpus with zero-safe guards."""
    n_docs = len(doc_tokens_list)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    doc_counters = [Counter(tokens) for tokens in doc_tokens_list]
    doc_lengths = [len(tokens) for tokens in doc_tokens_list]
    avgdl = sum(doc_lengths) / float(n_docs) if n_docs > 0 else 0.0
    if avgdl <= 0.0:
        return [0.0] * n_docs

    df: Counter[str] = Counter()
    for counter in doc_counters:
        for term in counter:
            df[term] += 1

    unique_q = list(dict.fromkeys(query_tokens))
    scores: list[float] = []
    for counter, dl in zip(doc_counters, doc_lengths):
        score = 0.0
        for term in unique_q:
            tf = counter.get(term, 0)
            if tf <= 0:
                continue
            freq = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            if denom > 0.0:
                score += idf * (tf * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def build_semantic_sparse_vector(text: str, extra_topics: tuple[str, ...] = ()) -> dict[str, float]:
    """Project legal text into a sparse concept + char-trigram vector."""
    norm = unicodedata.normalize("NFKC", text or "").lower()
    vec: dict[str, float] = {}
    for axis, terms in LEGAL_CONCEPT_AXES.items():
        hits = sum(1 for term in terms if term in norm)
        if hits > 0:
            vec[f"axis:{axis}"] = 1.0 + math.log1p(hits)
    for topic in extra_topics:
        vec[f"topic:{topic}"] = vec.get(f"topic:{topic}", 0.0) + 0.75
    compact = re.sub(r"\s+", "", norm)
    for idx in range(max(0, len(compact) - 2)):
        tri = compact[idx : idx + 3]
        if any("\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in tri):
            key = f"tri:{tri}"
            vec[key] = vec.get(key, 0.0) + 0.35
    return vec


def sparse_cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b.get(k, 0.0) for k, val in vec_a.items())
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_average_ranks_desc(scores: list[float]) -> list[float]:
    """Assign 1-based descending average ranks (scale-invariant for any c > 0)."""
    n = len(scores)
    if n == 0:
        return []
    indexed = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))
    ranks = [0.0] * n
    pos = 0
    while pos < n:
        end = pos
        while end + 1 < n and math.isclose(indexed[end + 1][1], indexed[pos][1], rel_tol=1e-12, abs_tol=1e-15):
            end += 1
        avg_rank = 0.5 * ((pos + 1) + (end + 1))
        for k in range(pos, end + 1):
            ranks[indexed[k][0]] = avg_rank
        pos = end + 1
    return ranks


def compute_empirical_quantiles(scores: list[float]) -> list[float]:
    """Compute strictly scale-invariant empirical CDF quantiles in [0, 1]."""
    n = len(scores)
    if n == 0:
        return []
    quantiles: list[float] = []
    for val in scores:
        if val <= 0.0:
            quantiles.append(0.0)
            continue
        less = 0
        equal = 0
        for other in scores:
            if math.isclose(other, val, rel_tol=1e-12, abs_tol=1e-15):
                equal += 1
            elif other < val:
                less += 1
        quantiles.append((less + 0.5 * equal) / float(n))
    return quantiles


def fuse_heterogeneous_channels(
    lexical_scores: list[float],
    semantic_scores: list[float],
    chunks: tuple[ClauseChunk, ...],
    rrf_k: int = 32,
    rrf_weight: float = 0.6,
    quantile_weight: float = 0.4,
    lexical_weight: float = 0.55,
    semantic_weight: float = 0.45,
) -> list[dict[str, float]]:
    """Fuse BM25 and semantic scores via scale-invariant RRF + empirical quantile blending."""
    n = len(chunks)
    if n == 0:
        return []
    lex_ranks = compute_average_ranks_desc(lexical_scores)
    sem_ranks = compute_average_ranks_desc(semantic_scores)
    lex_quantiles = compute_empirical_quantiles(lexical_scores)
    sem_quantiles = compute_empirical_quantiles(semantic_scores)

    # Normalize RRF into [0, 1] relative to theoretical rank-1 ceiling (independent of score scale)
    rrf_ceiling = (lexical_weight + semantic_weight) / float(rrf_k + 1)

    fused_rows: list[dict[str, float]] = []
    for idx in range(n):
        lex_pos = lexical_scores[idx] > 0.0
        sem_pos = semantic_scores[idx] > 0.0
        if not lex_pos and not sem_pos:
            fused_rows.append(
                {
                    "rrf": 0.0,
                    "quantile": 0.0,
                    "fused": 0.0,
                    "raw_logit": -3.5,
                }
            )
            continue

        rrf_raw = (
            (lexical_weight / float(rrf_k + lex_ranks[idx]) if lex_pos else 0.0)
            + (semantic_weight / float(rrf_k + sem_ranks[idx]) if sem_pos else 0.0)
        )
        rrf_norm = rrf_raw / rrf_ceiling if rrf_ceiling > 0.0 else 0.0
        quant_comb = lexical_weight * lex_quantiles[idx] + semantic_weight * sem_quantiles[idx]

        # Scale-invariant amendment precedence when an active amendment matches the query
        amendment_bonus = 0.08 if chunks[idx].edition_type == "amendment" else 0.0
        fused = rrf_weight * rrf_norm + quantile_weight * quant_comb + amendment_bonus

        # Derive uncalibrated raw support logit from scale-invariant match strength + dual-channel agreement
        both_bonus = 0.85 if (lex_pos and sem_pos) else -0.45
        raw_logit = -1.6 + 4.4 * fused + both_bonus
        fused_rows.append(
            {
                "rrf": rrf_norm,
                "quantile": quant_comb,
                "fused": fused,
                "raw_logit": raw_logit,
            }
        )
    return fused_rows
