"""Service facade for commercial lease clause slicing and offset verification."""

from __future__ import annotations

from typing import Any

from lease_rag_broker.section_slicer.clause_parser import (
    count_fullwidth_chars,
    extract_currency_mentions,
    infer_topic_tags,
    locate_sentence_spans,
    normalize_for_index,
    partition_long_span,
    split_raw_sections,
)
from lease_rag_broker.section_slicer.contracts import ClauseChunk, SliceRequest, SliceResult


class SectionSlicerService:
    """Slices lease master contracts and amendments with verifiable character-level offsets."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("section_slicer", {})
        self.default_max_chars = int(cfg.get("max_chunk_chars", 380))
        self.default_min_chars = int(cfg.get("min_chunk_chars", 24))

    def slice_edition(self, request: SliceRequest) -> SliceResult:
        raw_text = request.raw_text or ""
        max_chars = max(48, request.max_chunk_chars or self.default_max_chars)
        min_chars = max(8, min(request.min_chunk_chars or self.default_min_chars, max_chars // 2))
        sections = split_raw_sections(raw_text)
        warnings: list[str] = []
        if not sections:
            warnings.append(f"Edition '{request.edition_id}' produced zero non-empty clause sections")

        chunks: list[ClauseChunk] = []
        verified_count = 0
        seq = 0
        for clause_no, heading, sec_start, sec_end in sections:
            sub_spans = partition_long_span(raw_text, sec_start, sec_end, max_chars, min_chars)
            for part_idx, (c_start, c_end) in enumerate(sub_spans, start=1):
                seq += 1
                excerpt = raw_text[c_start:c_end]
                normalized = normalize_for_index(excerpt)
                mentions = extract_currency_mentions(excerpt, base_offset=c_start)
                sentences = locate_sentence_spans(excerpt, base_offset=c_start)
                tags = infer_topic_tags(normalized)
                part_suffix = f"-p{part_idx}" if len(sub_spans) > 1 else ""
                chunk_id = f"{request.edition_id}::C{seq:02d}{part_suffix}"
                chunk = ClauseChunk(
                    chunk_id=chunk_id,
                    lease_id=request.lease_id,
                    edition_id=request.edition_id,
                    edition_type=request.edition_type,
                    tenant_id=request.tenant_id,
                    building_id=request.building_id,
                    suite_no=request.suite_no,
                    clause_no=clause_no,
                    heading=heading,
                    char_start=c_start,
                    char_end=c_end,
                    raw_excerpt=excerpt,
                    normalized_text=normalized,
                    topic_tags=tags,
                    currency_mentions=mentions,
                    sentence_spans=sentences,
                )
                if chunk.verify_against_source(raw_text):
                    verified_count += 1
                else:
                    warnings.append(f"Offset mismatch detected for chunk '{chunk_id}'")
                chunks.append(chunk)

        return SliceResult(
            edition_id=request.edition_id,
            lease_id=request.lease_id,
            chunks=tuple(chunks),
            total_chars=len(raw_text),
            verified_offset_count=verified_count,
            fullwidth_char_count=count_fullwidth_chars(raw_text),
            warnings=tuple(warnings),
        )

    def slice_edition_record(self, edition_row: dict[str, Any]) -> SliceResult:
        request = SliceRequest(
            lease_id=str(edition_row["lease_id"]),
            edition_id=str(edition_row["edition_id"]),
            edition_type=str(edition_row.get("edition_type", "amendment")),
            tenant_id=str(edition_row["tenant_id"]),
            building_id=str(edition_row["building_id"]),
            suite_no=str(edition_row.get("suite_no", "")),
            raw_text=str(edition_row["raw_text"]),
            max_chunk_chars=self.default_max_chars,
            min_chunk_chars=self.default_min_chars,
        )
        return self.slice_edition(request)

    def verify_excerpt_offset(self, raw_text: str, char_start: int, char_end: int, expected: str) -> bool:
        if char_start < 0 or char_end > len(raw_text) or char_start >= char_end:
            return False
        return raw_text[char_start:char_end] == expected
