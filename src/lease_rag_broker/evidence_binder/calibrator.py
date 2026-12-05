"""Temperature scaling probability calibrator, ECE evaluator, and exact sentence binder."""

from __future__ import annotations

import math
import re
import unicodedata

from lease_rag_broker.evidence_binder.contracts import CalibrationReport


def sigmoid(logit: float) -> float:
    if logit >= 0.0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


def apply_temperature(logit: float, temperature: float) -> float:
    t = max(0.05, float(temperature))
    return sigmoid(float(logit) / t)


def compute_nll(logits: list[float], labels: list[int], temperature: float = 1.0) -> float:
    if not logits or len(logits) != len(labels):
        return 0.0
    eps = 1e-12
    total = 0.0
    for logit, y in zip(logits, labels):
        p = min(1.0 - eps, max(eps, apply_temperature(logit, temperature)))
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / float(len(logits))


def compute_ece(probabilities: list[float], labels: list[int], num_bins: int = 8) -> float:
    """Zero-safe Expected Calibration Error (ECE) over equal-width confidence bins."""
    n = len(probabilities)
    if n == 0 or len(labels) != n or num_bins <= 0:
        return 0.0
    ece = 0.0
    for bin_idx in range(num_bins):
        lo = bin_idx / float(num_bins)
        hi = (bin_idx + 1) / float(num_bins)
        bucket = [
            (p, y)
            for p, y in zip(probabilities, labels)
            if (lo <= p <= hi if bin_idx == num_bins - 1 else lo <= p < hi)
        ]
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / float(len(bucket))
        avg_acc = sum(y for _, y in bucket) / float(len(bucket))
        ece += (len(bucket) / float(n)) * abs(avg_acc - avg_conf)
    return ece


def fit_temperature_scaling(
    logits: list[float],
    labels: list[int],
    num_bins: int = 8,
    min_temp: float = 0.35,
    max_temp: float = 6.0,
) -> CalibrationReport:
    """Find optimal scalar temperature T > 0 minimizing NLL on validation logits."""
    n = len(logits)
    if n == 0 or len(labels) != n:
        return CalibrationReport(
            temperature=1.0,
            raw_ece=0.0,
            calibrated_ece=0.0,
            raw_nll=0.0,
            calibrated_nll=0.0,
            sample_count=0,
            ece_improved=False,
        )

    raw_probs = [apply_temperature(x, 1.0) for x in logits]
    raw_ece = compute_ece(raw_probs, labels, num_bins=num_bins)
    raw_nll = compute_nll(logits, labels, temperature=1.0)

    # Coarse grid search followed by golden-section local refinement
    best_t = 1.0
    best_nll = raw_nll
    steps = 60
    for idx in range(steps + 1):
        cand_t = min_temp + (max_temp - min_temp) * (idx / float(steps))
        cand_nll = compute_nll(logits, labels, temperature=cand_t)
        if cand_nll < best_nll:
            best_nll = cand_nll
            best_t = cand_t

    span = (max_temp - min_temp) / float(steps)
    lo = max(min_temp, best_t - span)
    hi = min(max_temp, best_t + span)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(28):
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        if compute_nll(logits, labels, c1) < compute_nll(logits, labels, c2):
            hi = c2
        else:
            lo = c1
    opt_t = 0.5 * (lo + hi)
    cal_nll = compute_nll(logits, labels, opt_t)
    if cal_nll > best_nll:
        opt_t = best_t
        cal_nll = best_nll

    cal_probs = [apply_temperature(x, opt_t) for x in logits]
    cal_ece = compute_ece(cal_probs, labels, num_bins=num_bins)
    return CalibrationReport(
        temperature=round(opt_t, 4),
        raw_ece=round(raw_ece, 4),
        calibrated_ece=round(cal_ece, 4),
        raw_nll=round(raw_nll, 4),
        calibrated_nll=round(cal_nll, 4),
        sample_count=n,
        ece_improved=cal_ece < raw_ece,
    )


def extract_cjk_and_ascii_terms(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", text or "").lower()
    terms: set[str] = set()
    for word in re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", norm):
        if len(word) >= 2:
            terms.add(word)
    for seq in re.findall(r"[\u4e00-\u9fff]+", norm):
        if len(seq) == 1:
            terms.add(seq)
        else:
            for idx in range(len(seq) - 1):
                terms.add(seq[idx : idx + 2])
    return terms


def compute_query_sentence_overlap(query_text: str, sentence_text: str) -> float:
    q_terms = extract_cjk_and_ascii_terms(query_text)
    s_terms = extract_cjk_and_ascii_terms(sentence_text)
    if not q_terms or not s_terms:
        return 0.0
    inter = len(q_terms & s_terms)
    return float(inter) / float(min(len(q_terms), 12))


def locate_best_sentence_span(
    raw_excerpt: str,
    chunk_char_start: int,
    query_text: str,
) -> tuple[int, int, str, float]:
    """Select the highest-overlap sentence inside raw_excerpt and return its global [start, end)."""
    candidates: list[tuple[float, int, int, str]] = []
    for match in re.finditer(r"[^\n。！？；]+[。！？；]?", raw_excerpt):
        seg = match.group(0)
        if not seg.strip():
            continue
        lead_ws = len(seg) - len(seg.lstrip(" \t\r\n"))
        trail_ws = len(seg) - len(seg.rstrip(" \t\r\n"))
        local_s = match.start() + lead_ws
        local_e = match.end() - trail_ws
        if local_e <= local_s:
            continue
        quote = raw_excerpt[local_s:local_e]
        overlap = compute_query_sentence_overlap(query_text, quote)
        # Prefer body sentences containing actual clause stipulations over bare short headings
        body_bonus = 0.08 if len(quote) >= 22 else 0.0
        candidates.append((overlap + body_bonus, chunk_char_start + local_s, chunk_char_start + local_e, quote))

    if not candidates:
        return (chunk_char_start, chunk_char_start + len(raw_excerpt), raw_excerpt, 0.0)
    candidates.sort(key=lambda item: (-item[0], item[1]))
    score, g_start, g_end, quote = candidates[0]
    raw_overlap = compute_query_sentence_overlap(query_text, quote)
    return (g_start, g_end, quote, round(raw_overlap, 4))
