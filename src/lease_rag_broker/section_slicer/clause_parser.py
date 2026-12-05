"""Clause heading detector, fullwidth-aware normalizer, and exact offset slicer."""

from __future__ import annotations

import re
import unicodedata

from lease_rag_broker.section_slicer.contracts import CurrencyMention

HEADING_LINE_RE = re.compile(
    r"^(?P<marker>"
    r"第\s*[一二三四五六七八九十百零0-9０-９]+(?:[\.．][0-9０-９]+)*\s*条"
    r"|补充条款\s*[0-9０-９]+(?:[\.．][0-9０-９]+)*"
    r"|Article\s+[IVXLCDM0-9]+(?:\.[0-9]+)*"
    r"|Clause\s+[0-9]+(?:\.[0-9]+)*(?:\([a-z0-9]+\))?"
    r")"
    r"(?:\s*[/／]\s*(?P<alt>(?:Clause|Article)\s+[A-Za-z0-9\.\(\)]+|第[0-9０-９\.]+条))?"
    r"(?:\s+(?P<title>[^\n]*))?$",
    re.MULTILINE,
)

CURRENCY_RE = re.compile(
    r"(?P<symbol>[￥¥$＄]|RMB|USD|HKD)\s*"
    r"(?P<amount>[0-9０-９]+(?:[,，][0-9０-９]{3})*(?:[\.．][0-9０-９]+)?)"
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；\n])|(?<=\.)\s+")

TOPIC_LEXICON: dict[str, tuple[str, ...]] = {
    "rent": ("租金", "月租金", "递增", "抽成", "保底", "销售额", "rent", "escalation"),
    "rent_free": ("免租", "装修期", "免租期", "fit-out", "rent-free"),
    "deposit": ("保证金", "押金", "deposit", "没收"),
    "termination": ("退租", "解约", "违约金", "通知期", "锁定期", "break", "termination"),
    "hvac_cam": ("空调", "加时费", "物业管理费", "排风", "维保费", "水电", "hvac", "cam"),
    "renewal": ("续租", "选择权", "优先续租", "renewal"),
    "sublease": ("转租", "分租", "股权变更", "转让", "sublease"),
    "premises": ("标的", "面积", "单元", "商铺", "实验室", "楼板荷载", "业态"),
}


def normalize_for_index(raw_text: str) -> str:
    """NFKC-normalize fullwidth digits/symbols for search indexing without mutating source offsets."""
    normalized = unicodedata.normalize("NFKC", raw_text)
    normalized = normalized.replace("￥", "¥").replace("，", ",").replace("．", ".")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    return normalized.strip()


def count_fullwidth_chars(raw_text: str) -> int:
    total = 0
    for ch in raw_text:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF60 or code in (0xFFE5, 0xFFE0, 0xFFE1):
            total += 1
    return total


def extract_currency_mentions(raw_text: str, base_offset: int = 0) -> tuple[CurrencyMention, ...]:
    mentions: list[CurrencyMention] = []
    for match in CURRENCY_RE.finditer(raw_text):
        raw_symbol = match.group("symbol")
        raw_amount = match.group("amount")
        norm_digits = unicodedata.normalize("NFKC", raw_amount).replace(",", "")
        try:
            amount_val = float(norm_digits)
        except ValueError:
            continue
        norm_symbol = unicodedata.normalize("NFKC", raw_symbol).replace("￥", "¥")
        mentions.append(
            CurrencyMention(
                symbol=norm_symbol,
                raw_token=match.group(0),
                normalized_amount=amount_val,
                char_start=base_offset + match.start(),
                char_end=base_offset + match.end(),
            )
        )
    return tuple(mentions)


def infer_topic_tags(normalized_text: str) -> tuple[str, ...]:
    lowered = normalized_text.lower()
    tags: list[str] = []
    for topic, keywords in TOPIC_LEXICON.items():
        if any(kw in lowered for kw in keywords):
            tags.append(topic)
    return tuple(tags) if tags else ("general_clause",)


def locate_sentence_spans(raw_text: str, base_offset: int) -> tuple[tuple[int, int], ...]:
    """Compute exact global [start, end) spans for each non-empty sentence inside raw_text."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in re.finditer(r"[^\n。！？；]+[。！？；]?|\n+", raw_text):
        seg = match.group(0)
        if not seg.strip():
            cursor = match.end()
            continue
        lead_ws = len(seg) - len(seg.lstrip(" \t\r\n"))
        trail_ws = len(seg) - len(seg.rstrip(" \t\r\n"))
        s_start = base_offset + match.start() + lead_ws
        s_end = base_offset + match.end() - trail_ws
        if s_end > s_start:
            spans.append((s_start, s_end))
        cursor = match.end()
    if not spans and raw_text.strip():
        lead_ws = len(raw_text) - len(raw_text.lstrip())
        trail_ws = len(raw_text) - len(raw_text.rstrip())
        spans.append((base_offset + lead_ws, base_offset + len(raw_text) - trail_ws))
    return tuple(spans)


def trim_span(raw_text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and raw_text[start] in " \t\r\n":
        start += 1
    while end > start and raw_text[end - 1] in " \t\r\n":
        end -= 1
    return start, end


def split_raw_sections(raw_text: str) -> list[tuple[str, str, int, int]]:
    """Split lease text by clause headings while preserving exact [start, end) character coordinates."""
    if not raw_text or not raw_text.strip():
        return []
    matches = list(HEADING_LINE_RE.finditer(raw_text))
    if not matches:
        s, e = trim_span(raw_text, 0, len(raw_text))
        return [("CLAUSE-0", "正文条款", s, e)] if e > s else []

    sections: list[tuple[str, str, int, int]] = []
    first_start = matches[0].start()
    preamble_s, preamble_e = trim_span(raw_text, 0, first_start)
    if preamble_e > preamble_s:
        sections.append(("PREAMBLE", "前言条款", preamble_s, preamble_e))

    for idx, match in enumerate(matches):
        seg_start = match.start()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        t_start, t_end = trim_span(raw_text, seg_start, seg_end)
        if t_end <= t_start:
            continue
        marker = normalize_for_index(match.group("marker"))
        alt = normalize_for_index(match.group("alt")) if match.group("alt") else ""
        title = normalize_for_index(match.group("title")) if match.group("title") else ""
        clause_no = f"{marker} / {alt}" if alt else marker
        heading = title or clause_no
        sections.append((clause_no, heading, t_start, t_end))
    return sections


def partition_long_span(
    raw_text: str,
    start: int,
    end: int,
    max_chunk_chars: int,
    min_chunk_chars: int,
) -> list[tuple[int, int]]:
    """Split an overly long clause along sentence boundaries without losing exact raw offsets."""
    if end - start <= max_chunk_chars:
        return [(start, end)]
    sentence_spans = locate_sentence_spans(raw_text[start:end], base_offset=start)
    if not sentence_spans:
        return [(start, end)]

    windows: list[tuple[int, int]] = []
    win_start = sentence_spans[0][0]
    win_end = sentence_spans[0][1]

    for s_start, s_end in sentence_spans[1:]:
        if (s_end - win_start) <= max_chunk_chars or (win_end - win_start) < min_chunk_chars:
            win_end = s_end
        else:
            windows.append((win_start, win_end))
            win_start = s_start
            win_end = s_end
    windows.append((win_start, win_end))

    # Hard-split any single sentence still exceeding max_chunk_chars
    final_windows: list[tuple[int, int]] = []
    for w_s, w_e in windows:
        if w_e - w_s <= max_chunk_chars:
            final_windows.append((w_s, w_e))
            continue
        pos = w_s
        while pos < w_e:
            nxt = min(w_e, pos + max_chunk_chars)
            ts, te = trim_span(raw_text, pos, nxt)
            if te > ts:
                final_windows.append((ts, te))
            pos = nxt
    return final_windows
