"""Public contracts for commercial lease structural clause slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CurrencyMention:
    """Normalized monetary amount anchored to an exact raw-text character span."""

    symbol: str
    raw_token: str
    normalized_amount: float
    char_start: int
    char_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClauseChunk:
    """Single commercial lease or amendment clause chunk with exact raw offsets."""

    chunk_id: str
    lease_id: str
    edition_id: str
    edition_type: str
    tenant_id: str
    building_id: str
    suite_no: str
    clause_no: str
    heading: str
    char_start: int
    char_end: int
    raw_excerpt: str
    normalized_text: str
    topic_tags: tuple[str, ...] = ()
    currency_mentions: tuple[CurrencyMention, ...] = ()
    sentence_spans: tuple[tuple[int, int], ...] = ()

    def verify_against_source(self, source_text: str) -> bool:
        if self.char_start < 0 or self.char_end > len(source_text) or self.char_start >= self.char_end:
            return False
        return source_text[self.char_start : self.char_end] == self.raw_excerpt

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["topic_tags"] = list(self.topic_tags)
        payload["currency_mentions"] = [m.to_dict() for m in self.currency_mentions]
        payload["sentence_spans"] = [list(span) for span in self.sentence_spans]
        return payload


@dataclass(frozen=True)
class SliceRequest:
    """Input envelope describing a lease or amendment edition to slice."""

    lease_id: str
    edition_id: str
    edition_type: str
    tenant_id: str
    building_id: str
    suite_no: str
    raw_text: str
    max_chunk_chars: int = 380
    min_chunk_chars: int = 24


@dataclass(frozen=True)
class SliceResult:
    """Structured slicing output with round-trip offset audit metrics."""

    edition_id: str
    lease_id: str
    chunks: tuple[ClauseChunk, ...]
    total_chars: int
    verified_offset_count: int
    fullwidth_char_count: int
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def all_offsets_verified(self) -> bool:
        return len(self.chunks) > 0 and self.verified_offset_count == len(self.chunks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "lease_id": self.lease_id,
            "chunk_count": len(self.chunks),
            "total_chars": self.total_chars,
            "verified_offset_count": self.verified_offset_count,
            "all_offsets_verified": self.all_offsets_verified,
            "fullwidth_char_count": self.fullwidth_char_count,
            "warnings": list(self.warnings),
            "chunks": [c.to_dict() for c in self.chunks],
        }
