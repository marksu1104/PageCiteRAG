"""Synthetic source-contract tests without parser runtime or external documents."""

from __future__ import annotations

import numpy as np
import pytest

from page_cite_rag.docling_adapter import DoclingChunkRetriever, DoclingSourceStore
from page_cite_rag.docling_source import DoclingSourceError
from page_cite_rag.span_citations import (
    SpanAnswerDraft,
    SpanCitationDraft,
    SpanClaimDraft,
    source_spans,
    validate_span_claims,
)
from page_cite_rag.workflows import read_verified_source


def _source():
    document = {
        "texts": [
            {
                "self_ref": "#/texts/0",
                "label": "text",
                "text": "Only when the condition holds.",
                "prov": [
                    {"page_no": 1, "bbox": {"l": 1, "t": 5, "r": 4, "b": 2}},
                    {"page_no": 2, "bbox": {"l": 1, "t": 5, "r": 4, "b": 2}},
                ],
            },
            {
                "self_ref": "#/texts/1",
                "label": "formula",
                "text": "",
                "prov": [{"page_no": 2, "bbox": {"l": 1, "t": 5, "r": 4, "b": 2}}],
            },
        ],
        "tables": [
            {
                "self_ref": "#/tables/0",
                "label": "table",
                "prov": [{"page_no": 2, "bbox": {"l": 1, "t": 5, "r": 4, "b": 2}}],
                "data": {
                    "num_rows": 1,
                    "num_cols": 2,
                    "table_cells": [
                        {
                            "text": "Metric",
                            "start_row_offset_idx": 0,
                            "end_row_offset_idx": 1,
                            "start_col_offset_idx": 0,
                            "end_col_offset_idx": 1,
                        },
                        {
                            "text": "42",
                            "start_row_offset_idx": 0,
                            "end_row_offset_idx": 1,
                            "start_col_offset_idx": 1,
                            "end_col_offset_idx": 2,
                        },
                    ],
                },
            }
        ],
    }
    chunks = [
        {
            "chunk": {
                "meta": {
                    "doc_items": [
                        {"self_ref": "#/texts/0"},
                        {"self_ref": "#/texts/1"},
                        {"self_ref": "#/tables/0"},
                    ]
                }
            },
            "search_text": "Only when the condition holds. Metric 42",
        }
    ]
    return document, chunks


def _store():
    document, chunks = _source()
    return DoclingSourceStore(
        document, chunks, source_sha256="a" * 64, source_name="sample.pdf", page_count=2
    )


def _cell(text, rows, columns, header=False):
    return {
        "text": text,
        "start_row_offset_idx": rows[0],
        "end_row_offset_idx": rows[1],
        "start_col_offset_idx": columns[0],
        "end_col_offset_idx": columns[1],
        "column_header": header,
    }


def _table_block(cells, rows, columns, **version):
    document, chunks = _source()
    document["tables"][0]["data"] = {"num_rows": rows, "num_cols": columns, "table_cells": cells}
    store = DoclingSourceStore(
        document, chunks, source_sha256="a" * 64, source_name="a.pdf", page_count=2, **version
    )
    return store.get_blocks(store.document_id)[1].text


def test_table_rows_repeat_merged_cells_and_keep_every_cell():
    cells = [
        _cell("Affective\ntest", (0, 1), (1, 3), header=True),
        _cell("Model", (1, 2), (0, 1), header=True),
        _cell("P", (1, 2), (1, 2), header=True),
        _cell("P|R", (1, 2), (2, 3), header=True),
        _cell("anger", (2, 3), (0, 3), header=True),
        _cell("B-M", (3, 4), (0, 1)),
        _cell("0.50", (3, 4), (1, 2)),
        _cell("ISE-M", (5, 6), (0, 1)),
        _cell("0.35", (3, 6), (2, 3)),
    ]
    assert _table_block(cells, 6, 3).splitlines() == [
        "Table (6 rows, 3 columns)",
        "|  | Affective test | Affective test |",
        "| Model | P | P\\|R |",
        "| anger | anger | anger |",
        "| --- | --- | --- |",
        "| B-M | 0.50 | 0.35 |",
        "|  |  | 0.35 |",
        "| ISE-M |  | 0.35 |",
    ]


def test_a_header_inside_the_table_does_not_move_the_header_rule():
    cells = [
        _cell("Team", (0, 1), (0, 1), header=True),
        _cell("F1", (0, 1), (1, 2), header=True),
        _cell("ltuorp", (1, 2), (0, 1)),
        _cell(".6323", (1, 2), (1, 2)),
        _cell("FLC", (2, 3), (0, 2), header=True),
        _cell("newspeak", (3, 4), (0, 1)),
        _cell(".2488", (3, 4), (1, 2)),
    ]
    lines = _table_block(cells, 4, 2).splitlines()
    assert lines[1:4] == ["| Team | F1 |", "| --- | --- |", "| ltuorp | .6323 |"]
    assert lines[4:] == ["| FLC | FLC |", "| newspeak | .2488 |"]


def test_documents_imported_before_table_rows_keep_their_saved_text():
    cells = [_cell("Metric", (0, 1), (0, 1)), _cell("42", (0, 1), (1, 2))]
    for version in ("docling-native-item-or-table/v2", "docling-native-item-or-table/v3"):
        assert _table_block(cells, 1, 2, adapter_version=version) == (
            "Table (1 rows, 2 columns)\n[rows 0–1; columns 0–1] Metric\n[rows 0–1; columns 1–2] 42"
        )


def test_virtual_units_are_native_items_or_structured_tables_not_pdf_offsets():
    store = _store()
    blocks = store.get_blocks(store.document_id)
    assert len(blocks) == 2
    assert blocks[0].text == "Only when the condition holds."
    assert blocks[1].text == "Table (1 rows, 2 columns)\n| Metric | 42 |"
    assert blocks[0].page_number is None
    assert blocks[1].page_number == 2
    assert store.chunk_block_ids == [tuple(block.block_id for block in blocks)]
    assert read_verified_source(store, store.document_id, blocks[0].block_id) == blocks[0]
    assert store.location_for(store.document_id, blocks[0].block_id)["pages"] == [1, 2]
    table = store.location_for(store.document_id, blocks[1].block_id)
    assert table["native_ref"] == "#/tables/0"
    assert table["kind"] == "table"
    assert table["table"]["cell_page_mapping"] == "unverified"
    assert table["pdf_character_offsets"] == "unavailable"


def test_existing_span_validator_accepts_table_cell_text_without_fabricated_page():
    store = _store()
    block = store.get_blocks(store.document_id)[1]
    span = next(span for span in source_spans((block,)) if "42" in span.text)
    draft = SpanAnswerDraft(
        status="answered",
        claims=(
            SpanClaimDraft(
                text="The value is 42.", citations=(SpanCitationDraft(span_id=span.span_id),)
            ),
        ),
    )
    citation = validate_span_claims(store, store.document_id, draft, (block,))[0].citations[0]
    assert "42" in citation.quote
    assert citation.page_number == 2
    assert citation.char_end <= len(block.text)


def test_unreadable_only_chunk_and_scope_violation_fail_closed():
    document, chunks = _source()
    chunks[0]["chunk"]["meta"]["doc_items"] = [{"self_ref": "#/texts/1"}]
    with pytest.raises(DoclingSourceError, match="no readable"):
        DoclingSourceStore(
            document, chunks, source_sha256="a" * 64, source_name="sample.pdf", page_count=2
        )
    store = _store()
    block = store.get_blocks(store.document_id)[0]
    assert store.get_block("b" * 64, block.block_id) is None
    assert store.location_for("b" * 64, block.block_id) is None


class _FakeEncoder:
    dimension = 2
    identity = {"model": "synthetic"}

    def encode_documents(self, texts):
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    def encode_queries(self, texts):
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def test_chunk_retrieval_returns_native_blocks_not_search_representation():
    document, chunks = _source()
    chunks[0]["search_text"] = "Metadata heading: condition; Metric 42"
    store = DoclingSourceStore(
        document, chunks, source_sha256="a" * 64, source_name="sample.pdf", page_count=2
    )
    retriever = DoclingChunkRetriever(store, chunks, _FakeEncoder())
    result = retriever.search("condition", top_k=3)
    assert result.method == "hybrid"
    assert result.document_id == store.document_id
    assert len(result.hits) == 2
    assert result.hits[0].block.text == "Only when the condition holds."
    assert all("Metadata heading" not in hit.block.text for hit in result.hits)
    assert retriever.last_query_plan["lexical_query"] == "condition"


def test_chunk_retrieval_can_restrict_candidate_chunks_before_ranking():
    document, chunks = _source()
    store = DoclingSourceStore(
        document, chunks, source_sha256="a" * 64, source_name="sample.pdf", page_count=2
    )
    retriever = DoclingChunkRetriever(store, chunks, _FakeEncoder())

    scoped = retriever.search("condition", top_k=1, allowed_chunk_indices=(0,))

    assert [group.chunk_index for group in scoped.context_groups] == [0]
    assert retriever.last_query_plan["scoped_chunk_count"] == 1
    with pytest.raises(ValueError, match="allowed chunk scope"):
        retriever.search("condition", top_k=1, allowed_chunk_indices=(1,))


def test_table_hit_uses_table_scope_when_chunker_does_not_expose_row_ids():
    document, chunks = _source()
    document["tables"][0]["data"]["num_cols"] = 12
    document["tables"][0]["data"]["table_cells"] = [
        {
            "text": f"value-{index}",
            "start_row_offset_idx": 0,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": index,
            "end_col_offset_idx": index + 1,
        }
        for index in range(12)
    ]
    chunks[0]["search_text"] = "Only when the condition holds. Metric " + " ".join(
        f"value-{index}" for index in range(12)
    )
    store = DoclingSourceStore(
        document, chunks, source_sha256="a" * 64, source_name="sample.pdf", page_count=2
    )
    assert len(store.get_blocks(store.document_id)) == 2
    retriever = DoclingChunkRetriever(store, chunks, _FakeEncoder())
    result = retriever.search("condition", top_k=1)
    assert len(result.context_groups) == 1
    assert len(result.hits) == 2
    assert result.hits[0].block.text == "Only when the condition holds."
    table_hit = next(hit for hit in result.hits if "Table (1 rows, 12 columns)" in hit.block.text)
    assert all(f"value-{index}" in table_hit.block.text for index in range(12))
    assert store.location_for(store.document_id, table_hit.block.block_id)["table"]["columns"] == 12
    assert result.context_groups[0].text == chunks[0]["search_text"]
    assert result.context_groups[0].source_refs == ("#/texts/0", "#/texts/1", "#/tables/0")
    assert set(result.context_groups[0].source_block_ids) == {
        hit.block.block_id for hit in result.hits
    }
    assert retriever.last_query_plan["selected_context_chunk_count"] == 1
    assert retriever.last_query_plan["selected_source_block_count"] == 2
    assert "context_groups" not in result.model_dump()
