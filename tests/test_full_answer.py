"""Full answers may use multiple cited paragraphs without trusting model locations."""

from __future__ import annotations

import json
import re

import pytest
from pydantic import ValidationError

from page_cite_rag.full_answer import FullAnswerDraft, FullAnswerWorkflow
from page_cite_rag.generation import (
    GenerationConfig,
    GenerationResult,
    GenerationStats,
    check_budget,
)
from page_cite_rag.ingest import prepare_source
from page_cite_rag.quote_first import QUOTE_FIRST_PROMPT_VERSION
from page_cite_rag.retrieval import SearchContextGroup, SearchHit, SearchResult
from page_cite_rag.store import SQLiteDocumentStore
from page_cite_rag.workflows import WorkflowConfig


class _Retriever:
    def __init__(self, document_id, blocks):
        self.document_id = document_id
        self.blocks = blocks

    def search(self, query, *, top_k=5):
        return SearchResult(
            document_id=self.document_id,
            index_id="synthetic-index",
            method="hybrid",
            query=query,
            hits=tuple(
                SearchHit(rank=index, score=1.0 / index, block=block)
                for index, block in enumerate(self.blocks[:top_k], 1)
            ),
            elapsed_ms=0.1,
        )


class _Model:
    identity = {"model": "synthetic"}

    def __init__(self, config):
        self.config = config
        self.seen = None
        self.seen_request = None
        self.seen_requests = []

    def generate(self, messages, response_model):
        assert response_model is None
        self.seen_requests.append((response_model, messages))
        self.seen = messages[1].content
        self.seen_request = {
            "messages": [m.model_dump(mode="json") for m in messages],
            "schema": None,
        }
        sources = re.findall(r"^\[(S\d+(?:_\d+)?)\] (.+)$", self.seen, re.MULTILINE)
        sources = [(sid, re.sub(r"^\(Section: .*?\) ", "", text)) for sid, text in sources]
        evidence = "\n".join(f'[{sid}] "{quote}"' for sid, quote in sources)
        ids = " ".join(f"[{sid}]" for sid, _ in sources[:2])
        value = (
            f"Evidence:\n{evidence}\n"
            "Reasoning: Condition A limits when the reported 42% increase applies.\n"
            f"Answer: The result rose by 42% only under condition A. {ids}"
        )
        self.seen_request["budget"] = check_budget(messages, None, self.config)
        return GenerationResult(
            value,
            GenerationStats(
                prompt_eval_count=100,
                eval_count=40,
                total_duration=100,
                load_duration=None,
                prompt_eval_duration=40,
                eval_duration=60,
                done_reason="stop",
                elapsed_ms=1.0,
            ),
            check_budget(messages, None, self.config),
        )

    def close(self):
        pass


def test_formal_answer_uses_short_ids_and_validates_multiple_source_paragraphs(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text("The result rose by 42%.\n\nOnly under condition A.\n", encoding="utf-8")
    prepared = prepare_source(path)
    store = SQLiteDocumentStore(tmp_path / "paper.sqlite3")
    store.ingest(prepared.document, prepared.iter_units())
    blocks = store.get_blocks(prepared.document.document_id)
    config = GenerationConfig(num_ctx=16384, num_predict=1536)
    model = _Model(config)
    workflow = FullAnswerWorkflow(
        SQLiteDocumentStore(store.database_path, read_only=True),
        prepared.document.document_id,
        _Retriever(prepared.document.document_id, blocks),
        model,
        config,
    )
    result = workflow.ask("How much, and under what condition?")
    assert result.status == "answered"
    assert result.prompt_version == QUOTE_FIRST_PROMPT_VERSION
    assert len(result.answer_claims) == 1
    assert len(result.detail_claims) == 0
    assert result.explanation == "The result rose by 42% only under condition A. [1] [2]"
    assert result.answer == "The result rose by 42% only under condition A."
    assert "[S1] The result rose by 42%." in model.seen
    assert "[S2] Only under condition A." in model.seen
    assert model.seen_request["schema"] is None
    assert result.answer_claims[0].citations[0].quote.startswith("The result rose")
    assert result.answer_claims[0].citations[1].quote.startswith("Only under")
    assert result.answer_claims[0].citations[0].char_start == 0


def test_precomputed_search_roundtrip_preserves_private_docling_context_groups(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text("First source.\n\nSecond source.\n", encoding="utf-8")
    prepared = prepare_source(path)
    store = SQLiteDocumentStore(tmp_path / "paper.sqlite3")
    store.ingest(prepared.document, prepared.iter_units())
    blocks = store.get_blocks(prepared.document.document_id)
    question = "What does the paper say?"
    group = SearchContextGroup(
        chunk_index=0,
        text="paper context",
        source_refs=("#/texts/0", "#/texts/1"),
        source_block_ids=tuple(block.block_id for block in blocks),
    )
    search = SearchResult(
        document_id=prepared.document.document_id,
        index_id="docling-index",
        method="hybrid",
        query=question,
        hits=tuple(
            SearchHit(rank=index, score=1 / index, block=block)
            for index, block in enumerate(blocks, 1)
        ),
        elapsed_ms=0.1,
        context_groups=(group,),
    )
    config = GenerationConfig(num_ctx=16384, num_predict=1536)
    model = _Model(config)
    workflow = FullAnswerWorkflow(
        SQLiteDocumentStore(store.database_path, read_only=True),
        prepared.document.document_id,
        _Retriever(prepared.document.document_id, blocks),
        model,
        config,
        WorkflowConfig(top_k=1),
    )

    class _NativeSource:
        def location_for(self, _document_id, _block_id):
            return {"native_ref": "#/texts/0", "pages": [1], "cell": None}

    workflow._native_source = _NativeSource()
    workflow._validate_context_group = lambda _group: None
    result = workflow.answer_from_context(question, blocks, context_groups=search.context_groups)

    assert result.status == "answered"
    assert len(model.seen_requests) == 1
    assert result.included_block_ids == tuple(block.block_id for block in blocks)


def test_partial_answer_keeps_supported_direct_answer_and_states_the_gap(tmp_path, monkeypatch):
    path = tmp_path / "paper.txt"
    path.write_text("The result rose by 42%.\n", encoding="utf-8")
    prepared = prepare_source(path)
    store = SQLiteDocumentStore(tmp_path / "paper.sqlite3")
    store.ingest(prepared.document, prepared.iter_units())
    blocks = store.get_blocks(prepared.document.document_id)
    config = GenerationConfig(num_ctx=16384, num_predict=1536)
    model = _Model(config)
    workflow = FullAnswerWorkflow(
        SQLiteDocumentStore(store.database_path, read_only=True),
        prepared.document.document_id,
        _Retriever(prepared.document.document_id, blocks),
        model,
        config,
    )

    draft = FullAnswerDraft.model_validate_json(
        json.dumps(
            {
                "status": "partial",
                "answer_claims": [
                    {
                        "claim_id": "C1",
                        "support": "direct",
                        "text": "The result rose by 42%.",
                        "citations": [{"source_id": "S1"}],
                    }
                ],
                "limitations": ["The supplied evidence does not state the requested condition."],
            }
        )
    )
    # Isolate the shared partial-result contract from writer-specific parsing.
    # The model still returns quote-first text and receives no JSON schema.
    monkeypatch.setattr(workflow, "_output_draft", lambda value, context: (draft, ()))
    result = workflow.ask("What was the result, and under what condition?")
    assert result.status == "partial"
    assert result.stop_reason == "partial"
    assert result.answer == "The result rose by 42%."
    assert "does not state the requested condition" in result.limitations[-1]
    assert result.answer_claims and not result.detail_claims


def test_generated_limitation_bounds_match_citation_materialization():
    from page_cite_rag.full_answer import FullAnswerDraft
    from page_cite_rag.span_citations import SpanAnswerDraft

    model = FullAnswerDraft
    assert model.model_json_schema()["properties"]["limitations"]["items"]["maxLength"] == 1000
    payload = {"status": "insufficient_evidence", "limitations": ["x" * 1000]}
    draft = model.model_validate_json(json.dumps(payload))
    SpanAnswerDraft(status=draft.status, claims=(), limitations=draft.limitations)
    payload["limitations"] = ["x" * 1086]
    with pytest.raises(ValidationError, match="string_too_long"):
        model.model_validate_json(json.dumps(payload))


def test_a_source_repeated_within_one_claim_is_cited_once_and_counted(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text("The result rose by 42%.\n\nOnly under condition A.\n", encoding="utf-8")
    prepared = prepare_source(path)
    store = SQLiteDocumentStore(tmp_path / "paper.sqlite3")
    store.ingest(prepared.document, prepared.iter_units())
    blocks = store.get_blocks(prepared.document.document_id)
    config = GenerationConfig(num_ctx=16384, num_predict=1536)
    model = _Model(config)
    workflow = FullAnswerWorkflow(
        SQLiteDocumentStore(store.database_path, read_only=True),
        prepared.document.document_id,
        _Retriever(prepared.document.document_id, blocks),
        model,
        config,
    )
    draft = FullAnswerDraft.model_validate_json(
        json.dumps(
            {
                "status": "answered",
                "answer_claims": [
                    {
                        "claim_id": "C1",
                        "text": "The result rose by 42% only under condition A.",
                        "support": "direct",
                        "citations": [
                            {"source_id": "S1"},
                            {"source_id": "S1"},
                            {"source_id": "S2"},
                        ],
                    }
                ],
            }
        )
    )
    claims, fields = workflow._verify_output(draft, blocks, language="en")
    assert [c.quote[:14] for c in claims[0].citations] == ["The result ros", "Only under con"]
    assert fields["citation_duplicates_removed"] == 1


def _claim(cid, source, support="direct", basis=None):
    claim = {"claim_id": cid, "text": f"Claim {cid}.", "citations": [{"source_id": source}]}
    claim["support"] = support
    if basis is not None:
        claim["inference_basis"] = basis
    return claim


def test_answer_claim_inference_without_basis_still_fails():
    from pydantic import ValidationError

    short = FullAnswerDraft
    payload = {
        "status": "answered",
        "answer_claims": [_claim("C1", "S1", "limited_inference")],
        "detail_claims": [],
        "limitations": [],
    }
    with pytest.raises(ValidationError, match="inference_basis"):
        short.model_validate_json(json.dumps(payload), strict=True)
