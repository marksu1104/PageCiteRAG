"""Small shared application boundary for CLI, local API and evaluation adapters."""

from __future__ import annotations

import re
from copy import copy
from dataclasses import dataclass
from typing import Literal

from page_cite_rag.full_answer import FullAnswerWorkflow
from page_cite_rag.hybrid import Retriever
from page_cite_rag.retrieval_profile import FORMAL_RETRIEVAL
from page_cite_rag.store import SQLiteDocumentStore
from page_cite_rag.workflows import (
    AnswerResult,
    AnswerWorkflow,
    Language,
    WorkflowConfig,
    resolve_answer_language,
)

RetrievalMethod = Literal["bm25", "dense", "hybrid"]


def _with_reference_pinning(store: SQLiteDocumentStore, document_id: str, retriever):
    """Share explicit "paragraph N" address lookup across every retrieval entry point."""
    from page_cite_rag.references import ReferencePinningRetriever, numbered_paragraph_blocks

    markers = numbered_paragraph_blocks(
        store, document_id, native_source=getattr(retriever, "store", None)
    )
    if not markers:
        return retriever
    return ReferencePinningRetriever(retriever, store, document_id, markers)


def document_retriever(
    store: SQLiteDocumentStore,
    document_id: str,
    method: RetrievalMethod,
    *,
    encoder=None,
    versioned_dense: bool = False,
    candidates: int | None = None,
) -> Retriever:
    """Load existing snapshots only; never build or silently switch an index."""
    if candidates is not None and (type(candidates) is not int or candidates < 1):
        raise ValueError("hybrid candidate budget must be a positive integer")
    if candidates is not None and method != "hybrid":
        raise ValueError("candidate override is only valid for hybrid retrieval")
    candidate_count = candidates or FORMAL_RETRIEVAL.candidates_per_branch
    record = store.get_document(document_id)
    if (
        record is not None
        and record.parser_name == "docling"
        and store.get_retrieval_manifest(document_id, "docling-native-document-v1") is not None
    ):
        if method != "hybrid" or encoder is None:
            raise ValueError("Docling source requires its explicit hybrid encoder and index")
        from page_cite_rag.docling_retrieval import load_retriever

        return _with_reference_pinning(
            store,
            document_id,
            load_retriever(
                store,
                document_id,
                encoder,
                candidates=candidate_count,
                constant=FORMAL_RETRIEVAL.rrf_constant,
            ),
        )
    lexical, dense = document_retriever_parts(
        store, document_id, method, encoder=encoder, versioned_dense=versioned_dense
    )
    if method == "bm25":
        return _with_reference_pinning(store, document_id, lexical)
    if method == "dense":
        return _with_reference_pinning(store, document_id, dense)
    from page_cite_rag.hybrid import HybridRetriever

    return _with_reference_pinning(
        store,
        document_id,
        HybridRetriever(
            lexical,
            dense,
            candidates=candidate_count,
            constant=FORMAL_RETRIEVAL.rrf_constant,
        ),
    )


def document_retriever_parts(
    store: SQLiteDocumentStore,
    document_id: str,
    method: RetrievalMethod,
    *,
    encoder=None,
    versioned_dense: bool = False,
) -> tuple[Retriever | None, Retriever | None]:
    """Return the scoped lexical/dense branches for fixed or rewritten routing."""
    from page_cite_rag.retrieval import BM25Retriever

    if method not in ("bm25", "dense", "hybrid"):
        raise ValueError("unsupported retrieval method")
    lexical = BM25Retriever(store, document_id) if method != "dense" else None
    if method == "bm25":
        return lexical, None
    if encoder is None:
        raise ValueError("dense retrieval needs an explicit matching encoder")
    from page_cite_rag.dense import DenseRetriever

    dense = DenseRetriever(store, document_id, encoder, versioned=versioned_dense)
    return lexical, dense


def document_workflow(
    store: SQLiteDocumentStore,
    document_id: str,
    retriever: Retriever | None,
    model,
    budget_config,
    *,
    top_k: int = FORMAL_RETRIEVAL.final_k,
    neighbor_blocks: int = 0,
) -> AnswerWorkflow:
    """Use one answer contract regardless of retrieval method or parser."""
    return FullAnswerWorkflow(
        store,
        document_id,
        retriever,
        model,
        budget_config,
        WorkflowConfig(top_k=top_k, neighbor_blocks=neighbor_blocks),
    )


def ask_document(
    workflow: AnswerWorkflow, question: str, *, language: Language = "auto"
) -> AnswerResult:
    return workflow.ask(question, language=language)


@dataclass(frozen=True)
class AgentAnswer:
    result: AnswerResult
    trace: dict


Mode = Literal["auto", "detail", "global", "deep"]
MODES: tuple[str, ...] = ("auto", "detail", "global", "deep")

# LlamaIndex 0.14.25, llama_index/core/selectors/prompts.py:
# DEFAULT_SINGLE_SELECT_PROMPT_TMPL, copied verbatim.
ROUTER_PROMPT = (
    "Some choices are given below. It is provided in a numbered list "
    "(1 to {num_choices}), where each item in the list corresponds to a summary.\n"
    "---------------------\n{context_list}\n---------------------\n"
    "Using only the choices above and not prior knowledge, return the choice that "
    "is most relevant to the question: '{query_str}'\n"
    # Project addition: require a number-only output.
    "Return only the number of the choice."
)
ROUTER_CHOICES = (
    "(1) Useful for questions about specific details in the document: facts, numbers, "
    "definitions, methods, or explaining a particular concept or passage.\n\n"
    "(2) Useful for questions about the document as a whole: its main idea or summary, "
    "its contributions, strengths and limitations, or comparisons and lists that span "
    "many sections."
)


def choose_mode(client, question: str) -> tuple[str, dict]:
    from page_cite_rag.generation import ChatMessage, ModelError

    record = {"mode": "detail", "reply": "", "error": None, "stats": None}
    prompt = ROUTER_PROMPT.format(num_choices=2, context_list=ROUTER_CHOICES, query_str=question)
    try:
        response = client.generate([ChatMessage(role="user", content=prompt)], None)
        reply = response.value
        record["reply"] = reply[:40]
        record["stats"] = response.stats.model_dump(mode="json")
        choice = re.search(r"[12]", reply)
        if choice:
            record["mode"] = "global" if choice.group() == "2" else "detail"
        else:
            record["error"] = "no_valid_choice"
    except ModelError as error:
        record["error"] = str(error)
    return record["mode"], record


Route = Literal["auto", "fixed", "agent"]
ROUTES: tuple[str, ...] = ("auto", "fixed", "agent")


def answer_question(
    workflow: FullAnswerWorkflow,
    question: str,
    *,
    language: Language = "auto",
    source_language: str = "unknown",
    mode: Mode = "detail",
    route: Route | None = None,
) -> AgentAnswer:
    """Select evidence using the shared writer admission and retrieval contracts."""
    from page_cite_rag.gpu_retrieval import StagedGpuSearch
    from page_cite_rag.retrieval_profile import RERANK_KEEP

    if mode not in MODES:
        raise ValueError("mode must be auto, detail, global or deep")
    if route is not None and route not in ROUTES:
        raise ValueError("route must be auto, fixed or agent")
    language = resolve_answer_language(question, language)
    requested_mode = mode
    router = None
    if route is None:
        if mode == "auto":
            mode, router = choose_mode(workflow._model, question)
        route = "agent" if mode == "deep" else "auto"
    else:
        mode = "deep" if route == "agent" else "detail"
        requested_mode = mode
    trace = {
        "version": "routed-answer/v5",
        "requested_mode": requested_mode,
        "mode": mode,
        "requested_route": route,
        "route": "fixed",
        "reason": "requested" if route == "fixed" else "rerank_unavailable",
    }
    if router is not None:
        trace["router"] = router
    if mode == "global":
        if _cover_agent_ready(workflow) and not workflow.whole_document_fits(
            question, language=language
        ):
            # On 70 unseen LooGLE paper summaries (2026-11-17, all too long to fit) the coverage
            # agent was more faithful than map-reduce at the same completeness and about twice
            # as fast; map-reduce stays for setups without the agent.
            trace.update(route="agent_cover", reason="whole_document_exceeds_context")
            cover = _with_agent_retrieval(workflow)
            return _agent_answer(cover, question, language, trace, strategy="cover")
        from page_cite_rag.global_answer import answer_global

        run = answer_global(workflow, question, language=language)
        trace.update(route="global", reason="requested", global_trace=run.trace)
        return AgentAnswer(run.result, trace)
    if route == "agent":
        from page_cite_rag.ollama_backend import OllamaGgufClient

        retriever = workflow._retriever
        if not isinstance(retriever, StagedGpuSearch) or retriever.method != "hybrid":
            raise ValueError("agent requires --native-gpu and --method hybrid")
        if not isinstance(workflow._model, OllamaGgufClient):
            raise ValueError("agent requires --backend pinned-ollama (OllamaGgufClient)")
        trace.update(route="agent", reason="requested")
        # serve and mcp build one reranking search for auto mode; a per-request deep question
        # searches as the validated agent did (no reranker), like the coverage agent.
        return _agent_answer(
            _with_agent_retrieval(workflow), question, language, trace, strategy="chain"
        )
    if route == "auto":
        if workflow.whole_document_fits(question, language=language):
            result = workflow.answer_from_context(
                question, workflow._store.get_blocks(workflow.document_id), language=language
            )
            trace.update(route="whole_document_context", reason="fits_context")
            return AgentAnswer(result, trace)
        if (
            isinstance(workflow._retriever, StagedGpuSearch)
            and workflow._retriever.reranker_model_path is not None
        ):
            workflow = copy(workflow)
            workflow.config = workflow.config.model_copy(update={"top_k": RERANK_KEEP})
            trace.update(route="reranked", reason="whole_document_exceeds_context")
    return AgentAnswer(ask_document(workflow, question, language=language), trace)


def _cover_agent_ready(workflow) -> bool:
    """Whether this setup has the agent: pinned 9B and native-GPU hybrid search (not CPU or
    API retrieval, which keep the map-reduce route)."""
    from page_cite_rag.gpu_retrieval import StagedGpuSearch
    from page_cite_rag.ollama_backend import OllamaGgufClient

    retriever = workflow._retriever
    return (
        isinstance(retriever, StagedGpuSearch)
        and retriever.method == "hybrid"
        and isinstance(workflow._model, OllamaGgufClient)
    )


def _with_agent_retrieval(workflow):
    """The same workflow searching as deep mode does (no reranker), as the agent was validated."""
    view = workflow._retriever.agent_view()
    if view is workflow._retriever:
        return workflow
    cover = copy(workflow)
    cover._retriever = view
    return cover


def _agent_answer(workflow, question: str, language, trace: dict, *, strategy: str) -> AgentAnswer:
    from page_cite_rag.evidence_agent import run_evidence_agent

    with workflow._retriever.session():
        run = run_evidence_agent(
            workflow, workflow._model, question, language=language, strategy=strategy
        )
    trace.update(
        {
            "agent_version": run.trace["version"],
            "agent_strategy": strategy,
            "model_calls": len(run.trace["model_calls"]),
            **{
                key: run.trace[key]
                for key in (
                    "tool_call_repairs",
                    "handoff_reason",
                    "context_check",
                    "search_steps",
                    "token_usage",
                )
            },
        }
    )
    return AgentAnswer(run.answer, trace)


def explain_source(
    workflow: AnswerWorkflow,
    block_id: str,
    question: str,
    *,
    language: Language = "auto",
) -> AnswerResult:
    return workflow.explain(block_id, question=question, language=language)
