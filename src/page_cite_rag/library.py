"""Find the paper that best matches a question, from the vectors each paper already has."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from page_cite_rag.docling_retrieval import _kind, load_index_vectors
from page_cite_rag.embedding import EmbeddingEncoder
from page_cite_rag.retrieval import RetrievalError
from page_cite_rag.source_outline import OUTLINE_KIND, SourceOutline
from page_cite_rag.store import SQLiteDocumentStore


@dataclass(frozen=True)
class PaperMatch:
    document_id: str
    title: str
    source_name: str
    score: float


@dataclass(frozen=True)
class PaperRanking:
    matches: tuple[PaperMatch, ...]
    not_searched: tuple[str, ...]

    def report(self) -> dict:
        return {
            "chosen": asdict(self.matches[0]),
            "candidates": [asdict(match) for match in self.matches[:5]],
            "searched": len(self.matches),
            "not_searched": list(self.not_searched),
        }

    def lines(self) -> list[str]:
        best = self.matches[0]
        lines = [f"Paper: {best.title} ({best.source_name})"]
        if len(self.matches) > 1:
            lines.append("Also close: " + "; ".join(match.title for match in self.matches[1:4]))
        if self.not_searched:
            lines.append(f"Not searched (no hybrid index): {len(self.not_searched)}")
        return lines


def _title(store: SQLiteDocumentStore, document_id: str) -> str | None:
    """The first heading, which is the title in nearly every paper."""
    raw = store.get_retrieval_manifest(document_id, OUTLINE_KIND)
    sections = SourceOutline.model_validate_json(raw).sections if raw is not None else ()
    return next((section.title for section in sections if section.title), None)


def rank_papers(
    store: SQLiteDocumentStore, question: str, encoder: EmbeddingEncoder
) -> PaperRanking:
    """Score each paper by the mean of its three best passages; one question, one encoding."""
    query = encoder.encode_queries([question])[0]
    matches, not_searched = [], []
    for document in store.list_documents():
        raw = store.get_retrieval_manifest(document.document_id, _kind(encoder))
        if raw is None:
            not_searched.append(document.source_name)
            continue
        scores = load_index_vectors(raw, document.document_id, encoder) @ query
        matches.append(
            PaperMatch(
                document.document_id,
                _title(store, document.document_id) or document.source_name,
                document.source_name,
                float(np.sort(scores)[-3:].mean()),
            )
        )
    if not matches:
        raise RetrievalError(
            "no paper in this database has a hybrid index; run index --method hybrid"
        )
    matches.sort(key=lambda match: (-match.score, match.document_id))
    return PaperRanking(tuple(matches), tuple(not_searched))
