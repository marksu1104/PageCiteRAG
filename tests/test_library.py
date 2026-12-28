from __future__ import annotations

import base64
import hashlib
import json
import zlib

import numpy as np
import pytest

from page_cite_rag.docling_retrieval import _kind, build_index
from page_cite_rag.library import rank_papers
from page_cite_rag.retrieval import RetrievalError
from page_cite_rag.store import SQLiteDocumentStore
from tests.test_docling_document import _bundle, _Encoder


class _RankEncoder(_Encoder):
    def __init__(self):
        super().__init__()
        self.query_calls = 0

    def encode_documents(self, texts):
        self.document_calls += 1
        return np.array([self.vectors[texts[0]] for _ in texts], dtype=np.float32)

    def encode_queries(self, texts):
        self.query_calls += 1
        return np.array([[1.0, 0.0]], dtype=np.float32)


def _add_paper(store, name, sha):
    bundle = _bundle(source_name=name, source_sha256=sha * 64)
    store.ingest(
        bundle.metadata,
        bundle.units(),
        block_factory=bundle.block_factory,
        source_manifests=bundle.source_manifests(),
    )
    return bundle.metadata.document_id


def _replace_vectors(store, document_id, encoder, vectors):
    raw = store.get_retrieval_manifest(document_id, _kind(encoder))
    manifest = json.loads(raw)
    matrix = np.asarray(vectors, dtype="<f4")
    vector_bytes = matrix.tobytes()
    manifest["shape"] = list(matrix.shape)
    manifest["vectors_sha256"] = hashlib.sha256(vector_bytes).hexdigest()
    manifest["vectors_zlib_base64"] = base64.b64encode(zlib.compress(vector_bytes)).decode("ascii")
    store.save_retrieval_manifest(document_id, _kind(encoder), json.dumps(manifest))


def test_rank_papers_selects_best_and_lists_missing_index(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "papers.sqlite3")
    first = _add_paper(store, "near.pdf", "b")
    second = _add_paper(store, "far.pdf", "c")
    _add_paper(store, "missing.pdf", "d")
    encoder = _RankEncoder()
    encoder.vectors = {"Results. The increase is 42% only under condition A. 42%": [1.0, 0.0]}
    build_index(store, first, encoder)
    encoder.vectors = {"Results. The increase is 42% only under condition A. 42%": [0.0, 1.0]}
    build_index(store, second, encoder)
    ranking = rank_papers(SQLiteDocumentStore(store.database_path, read_only=True), "q", encoder)
    assert [match.document_id for match in ranking.matches] == [first, second]
    assert ranking.not_searched == ("missing.pdf",)
    assert ranking.lines()[0].endswith("(near.pdf)")
    assert ranking.lines()[-1] == "Not searched (no hybrid index): 1"
    assert encoder.query_calls == 1


def test_rank_papers_checks_vector_digest_and_empty_index_error(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "papers.sqlite3")
    document_id = _add_paper(store, "paper.pdf", "e")
    encoder = _RankEncoder()
    encoder.vectors = {"Results. The increase is 42% only under condition A. 42%": [1.0, 0.0]}
    build_index(store, document_id, encoder)
    raw = store.get_retrieval_manifest(document_id, _kind(encoder))
    manifest = json.loads(raw)
    manifest["vectors_sha256"] = "0" * 64
    store.save_retrieval_manifest(document_id, _kind(encoder), json.dumps(manifest))
    with pytest.raises(RetrievalError, match="Docling index vectors changed"):
        rank_papers(store, "q", encoder)
    with pytest.raises(RetrievalError, match="no paper in this database has a hybrid index"):
        rank_papers(SQLiteDocumentStore(tmp_path / "empty.sqlite3"), "q", encoder)


def test_rank_uses_top_three_chunk_average_and_supports_one_chunk(tmp_path):
    store = SQLiteDocumentStore(tmp_path / "papers.sqlite3")
    many = _add_paper(store, "many.pdf", "f")
    focused = _add_paper(store, "focused.pdf", "1")
    single = _add_paper(store, "single.pdf", "2")
    encoder = _RankEncoder()
    encoder.vectors = {"Results. The increase is 42% only under condition A. 42%": [1.0, 0.0]}
    for document_id in (many, focused, single):
        build_index(store, document_id, encoder)
    _replace_vectors(store, many, encoder, [[0.2, 0.98]] * 20)
    _replace_vectors(store, focused, encoder, [[0.9, 0.44]] * 3)
    _replace_vectors(store, single, encoder, [[0.5, 0.87]])
    matches = rank_papers(store, "q", encoder).matches
    assert [match.document_id for match in matches] == [focused, single, many]
    assert matches[0].score == pytest.approx(0.9)
    assert matches[1].score == pytest.approx(0.5)
