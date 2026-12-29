"""Writer-reported need coverage linked to cited claims."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator


class RequirementCoverage(BaseModel):
    """Writer-reported coverage linked to cited claims, not a semantic quality score."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    _deviations: list[dict] = PrivateAttr(default_factory=list)
    need_id: str
    status: Literal["answered", "partial", "missing"]
    claim_ids: tuple[str, ...] = Field(default=(), max_length=18)
    gap: str = Field(default="", max_length=400)

    @field_validator("need_id")
    @classmethod
    def valid_need_id(cls, value: str) -> str:
        # T4 H09 hard: coverage IDs need the planner/claim namespaces to remain resolvable.
        if not re.fullmatch(r"need-\d{2}", value):
            raise ValueError("coverage requires a stable need ID")
        return value

    @model_validator(mode="after")
    def consistent_evidence(self) -> RequirementCoverage:
        # The schema allows any string claim ID; the answer relinks irregular IDs to its
        # renumbered claims and discards links it cannot resolve.
        if len(set(self.claim_ids)) != len(self.claim_ids):
            # T4 N05 normalize: merge repeated coverage links, retaining every distinct link.
            self._deviations.append(
                {
                    "type": "duplicate_coverage_link",
                    "count": len(self.claim_ids) - len(set(self.claim_ids)),
                }
            )
            object.__setattr__(self, "claim_ids", tuple(dict.fromkeys(self.claim_ids)))
        # Coverage is advisory metadata; the answer owns removal of inconsistent items.
        if (self.status == "missing") != (not self.claim_ids):
            self._deviations.append({"type": "coverage_claim_status_mismatch", "count": 1})
        if self.status != "answered" and not self.gap.strip():
            self._deviations.append({"type": "coverage_missing_gap", "count": 1})
        # T4 N09 normalize: an explicit gap makes coverage partial; preserve the complete text.
        if self.status == "answered" and self.gap:
            self._deviations.append({"type": "coverage_gap_status", "count": 1})
            object.__setattr__(self, "status", "partial")
        return self
