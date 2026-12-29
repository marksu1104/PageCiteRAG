"""Complete, cited answers with short IDs mapped to saved source text."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass
from typing import Literal, Sequence

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from page_cite_rag.citations import CitationError, ClaimDraft, LimitationText
from page_cite_rag.generation import (
    ChatMessage,
    ContextBudgetError,
    GenerationStats,
    OutputFailureAccounting,
    OutputValidationError,
    PromptBudget,
    budget_for_model,
)
from page_cite_rag.models import Block
from page_cite_rag.quote_first import (
    QUOTE_FIRST_PROMPT_VERSION,
    SECOND_LOOK_VERSION,
    QuoteFirstParse,
    _deviation,
    attribute_uncited_answer,
    parse_quote_first,
    parse_truncated_evidence,
    quote_answer_sources,
    quote_first_draft,
    quote_first_explanation,
    quote_first_messages,
    repair_source_ids,
    second_look_draft,
    second_look_messages,
    verify_quotes,
)
from page_cite_rag.reading_plan import RequirementCoverage
from page_cite_rag.retrieval import SearchContextGroup
from page_cite_rag.span_citations import (
    SourceSpan,
    SpanAnswerDraft,
    SpanCitationDraft,
    SpanClaimDraft,
    source_spans,
    validate_span_claims,
)
from page_cite_rag.workflows import (
    AnswerResult,
    AnswerWorkflow,
    Language,
    Mode,
    WorkflowError,
    resolve_answer_language,
)

MAX_GENERAL_DETAIL_CLAIMS = 15


class _VerifiedAnswerSpanDraft(SpanAnswerDraft):
    """Citation-verification container for every answer and detail claim of one answer."""

    claims: tuple[SpanClaimDraft, ...] = Field(default=(), max_length=3 + MAX_GENERAL_DETAIL_CLAIMS)


WRITER_BUDGET_VERSION = "writer-support-fields/v2"


@dataclass(frozen=True)
class _TruncatedReply:
    """Verified quotes from a quote-first reply that hit the output limit before answering."""

    extracted: QuoteFirstParse
    verified_ids: tuple[str, ...]
    deviations: tuple[dict, ...]
    accounting: OutputFailureAccounting
    # The original failure, raised again when neither the quotes nor a second look give an answer.
    error: OutputValidationError | None = None


class ShortCitationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_id: str = Field(pattern=r"^S[1-9][0-9]*(?:_[1-9][0-9]*)?$")


class FullClaimDraft(ClaimDraft):
    _deviations: list[dict] = PrivateAttr(default_factory=list)
    claim_id: str
    citations: tuple[ShortCitationDraft, ...] = Field(min_length=1, max_length=8)
    support: Literal["direct", "limited_inference"]
    inference_basis: str | None = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_support(self) -> FullClaimDraft:
        _validate_support(self.support, self.inference_basis)
        if self.support == "direct" and self.inference_basis is not None:
            # T4 N06 normalize: preserve reasoning and label it inference in every answer format.
            self._deviations.append({"type": "support_with_basis", "count": 1})
            object.__setattr__(self, "support", "limited_inference")
        return self


def _validate_support(support, basis):
    # T4 H07 hard: inference premises and choice/support metadata need their required content.
    if support == "limited_inference" and (basis is None or not basis.strip()):
        raise ValueError("limited inference requires a nonblank inference_basis")


def _validate_claim_ids(claim_ids: Sequence[str]) -> None:
    # T4 H08 hard: duplicate/malformed claim identities make coverage links ambiguous or unusable.
    if any(
        not isinstance(cid, str) or not re.fullmatch(r"C[1-9][0-9]*", cid) for cid in claim_ids
    ) or len(set(claim_ids)) != len(claim_ids):
        raise ValueError("claim IDs must be unique and nonblank")
    # T4 N04 normalize: claim order is advisory; verification renumbers IDs and remaps every link.


class FullAnswerDraft(BaseModel):
    _deviations: list[dict] = PrivateAttr(default_factory=list)
    _explanation: str | None = PrivateAttr(default=None)
    _explanation_sources: tuple[str, ...] = PrivateAttr(default=())
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    status: Literal["answered", "partial", "insufficient_evidence"]
    answer_claims: tuple[FullClaimDraft, ...] = Field(default=(), max_length=3)
    detail_claims: tuple[FullClaimDraft, ...] = Field(
        default=(), max_length=MAX_GENERAL_DETAIL_CLAIMS
    )
    limitations: tuple[LimitationText, ...] = Field(default=(), max_length=8)
    requirement_coverage: tuple[RequirementCoverage, ...] = Field(default=(), max_length=12)

    @field_validator("limitations")
    @classmethod
    def bounded_limitations(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value.strip() or len(value) > 1000 for value in values):
            raise ValueError("limitations must be nonblank bounded strings")
        return values

    @model_validator(mode="after")
    def validate_answer_contract(self) -> FullAnswerDraft:
        total = len(self.answer_claims) + len(self.detail_claims)
        if total > 3 + MAX_GENERAL_DETAIL_CLAIMS:
            raise ValueError("answer and detail claims exceed the general answer limit")
        if self.status in ("answered", "partial") and not self.answer_claims:
            raise ValueError("answered output requires a direct answer")
        if self.status == "partial" and not self.limitations:
            raise ValueError("partial output must identify the missing requested information")
        if self.status == "insufficient_evidence" and total:
            raise ValueError("insufficient-evidence output must not contain answer claims")
        claim_ids = [claim.claim_id for claim in (*self.answer_claims, *self.detail_claims)]
        regular = re.compile(r"C[1-9][0-9]*")
        repeated = {cid for cid in claim_ids if claim_ids.count(cid) > 1}
        irregular = {cid for cid in claim_ids if not regular.fullmatch(cid)} - repeated
        relinked: dict[str, str] = {}
        if repeated or irregular:
            # T4 N11 normalize: the schema allows any string ID. Keep every claim under a
            # fresh C-number; unique irregular IDs are relinked, repeated IDs are ambiguous.
            next_number = 1 + max(
                (int(cid[1:]) for cid in claim_ids if regular.fullmatch(cid)), default=0
            )
            kept: set[str] = set()

            def regular_id(claim):
                nonlocal next_number
                cid = claim.claim_id
                if regular.fullmatch(cid) and cid not in kept:
                    kept.add(cid)
                    return claim
                fresh = f"C{next_number}"
                next_number += 1
                if cid in irregular:
                    relinked[cid] = fresh
                return claim.model_copy(update={"claim_id": fresh})

            object.__setattr__(
                self, "answer_claims", tuple(regular_id(c) for c in self.answer_claims)
            )
            object.__setattr__(
                self, "detail_claims", tuple(regular_id(c) for c in self.detail_claims)
            )
            if repeated:
                self._deviations.append(
                    {"type": "duplicate_claim_id", "count": len(claim_ids) - len(set(claim_ids))}
                )
            if irregular:
                self._deviations.append({"type": "irregular_claim_id", "count": len(irregular)})
            claim_ids = [claim.claim_id for claim in (*self.answer_claims, *self.detail_claims)]
        _validate_claim_ids(claim_ids)
        unique_coverage = {}
        conflicted = set()
        for item in self.requirement_coverage:
            if repeated.intersection(item.claim_ids):
                self._deviations.append({"type": "coverage_ambiguous_claim", "count": 1})
                continue
            if relinked.keys() & set(item.claim_ids):
                item = item.model_copy(
                    update={"claim_ids": tuple(relinked.get(cid, cid) for cid in item.claim_ids)}
                )
            if any(
                d["type"] in {"coverage_claim_status_mismatch", "coverage_missing_gap"}
                for d in item._deviations
            ):
                self._deviations.extend(item._deviations)
                continue
            if any(cid not in claim_ids for cid in item.claim_ids):
                self._deviations.append({"type": "coverage_absent_claim", "count": 1})
                continue
            if item.need_id in conflicted:
                continue
            if item.need_id in unique_coverage:
                if item.model_dump() != unique_coverage[item.need_id].model_dump():
                    self._deviations.append({"type": "conflicting_need_coverage", "count": 1})
                    del unique_coverage[item.need_id]
                    conflicted.add(item.need_id)
                else:
                    self._deviations.append({"type": "duplicate_need_coverage", "count": 1})
            else:
                unique_coverage[item.need_id] = item
        object.__setattr__(self, "requirement_coverage", tuple(unique_coverage.values()))
        # T4 N10 normalize: adjust status metadata, preserving claims, limitations and gaps.
        if self.requirement_coverage:
            expected = (
                "insufficient_evidence"
                if all(item.status == "missing" for item in self.requirement_coverage)
                else "answered"
                if all(item.status == "answered" for item in self.requirement_coverage)
                else "partial"
            )
            if self.status != expected:
                deviation = {"type": "coverage_status_mismatch", "count": 1}
                if deviation not in self._deviations:
                    self._deviations.append(deviation)
                status = "partial" if expected != "answered" or self.limitations else "answered"
                object.__setattr__(self, "status", status)
                if status == "partial" and not self.limitations:
                    # All gaps stay in coverage; repeat one as the required answer limitation.
                    gaps = [item.gap for item in self.requirement_coverage if item.gap.strip()]
                    object.__setattr__(self, "limitations", (gaps[0],))
        return self


def _spans(blocks: Sequence[Block]):
    ordinals = {block.block_id: block.ordinal for block in blocks}
    counts: dict[str, int] = {}
    result = {}
    for span in source_spans(blocks):
        prefix = f"S{ordinals[span.block_id]}"
        counts[prefix] = counts.get(prefix, 0) + 1
        source_id = prefix if counts[prefix] == 1 else f"{prefix}_{counts[prefix]}"
        if source_id in result:
            raise CitationError("context contains duplicate source identifiers")
        result[source_id] = span
    return result


class FullAnswerWorkflow(AnswerWorkflow):
    """Use the shared search/admission/budget path with a fuller answer contract."""

    def __init__(
        self,
        store,
        document_id,
        retriever,
        model,
        budget_config,
        config=None,
    ):
        super().__init__(store, document_id, retriever, model, budget_config, config)
        self._search_findings: tuple[tuple[str, str], ...] = ()
        self._search_steps: tuple[str, ...] = ()
        self._second_look = True
        self.prompt_version = QUOTE_FIRST_PROMPT_VERSION
        record = store.get_document(document_id)
        self._native_source = None
        self._native_chunks: tuple[dict, ...] = ()
        self._section_titles: dict[int, str] = {}
        outline = self.source_outline()
        if outline is not None:
            self._section_titles = {
                ordinal: section.title
                for section in outline.sections
                if section.title
                for ordinal in range(section.start_ordinal, section.end_ordinal + 1)
            }
        if record.parser_name == "docling":
            from page_cite_rag.docling_document import has_native_source, load_bundle

            if has_native_source(store, document_id):
                bundle = load_bundle(store, document_id)
                self._native_source = bundle.source
                self._native_chunks = tuple(bundle.chunks)

    def whole_document_fits(self, question: str, *, language: Language = "zh-Hant") -> bool:
        """Check exact writer admission without generating an answer."""
        language = resolve_answer_language(question, language)
        self._validate_request(question, language)
        blocks = self._store.get_blocks(self.document_id)
        # One token covers at most a few dozen characters, so far more text than 32 characters
        # per context token cannot fit; skip tokenizing a whole collection to learn that.
        if sum(len(block.text) for block in blocks) > 32 * self._budget_config.num_ctx:
            return False
        try:
            selected, omitted, _, _ = self._context(question, language, "ask", blocks, None)
        except ContextBudgetError:
            return False
        return not omitted and len(selected) == len(blocks)

    def answer_from_context(
        self,
        question: str,
        blocks: Sequence[Block],
        *,
        language: Language = "zh-Hant",
        context_groups: Sequence[SearchContextGroup] = (),
        before_generation: Callable[[PromptBudget], None] | None = None,
        after_generation: Callable[[GenerationStats], None] | None = None,
        search_steps: Sequence[str] = (),
        search_findings: Sequence[tuple[str, str]] = (),
        second_look: bool = True,
    ) -> AnswerResult:
        """Pass bounded, unverified search hints only to the quote-first writer.

        second_look=False keeps "insufficient evidence" as the final word, for callers where
        that is an ordinary outcome (one section of a long document) or was measured that way.
        """
        if isinstance(search_steps, (str, bytes)) or not isinstance(search_steps, Sequence):
            raise ValueError("search steps must be a sequence of queries")
        if len(search_steps) > 16 or any(
            not isinstance(q, str) or not q.strip() or len(q) > 300 for q in search_steps
        ):
            raise ValueError("search steps require at most 16 nonempty queries of 300 characters")
        if isinstance(search_findings, (str, bytes)) or not isinstance(search_findings, Sequence):
            raise ValueError("search findings must be a sequence of fact/passage pairs")
        passage_ids = {f"P{block.ordinal}" for block in blocks} if search_findings else set()
        if len(search_findings) > 8 or any(
            not isinstance(item, (tuple, list))
            or len(item) != 2
            or not isinstance(item[0], str)
            or not item[0].strip()
            or len(item[0]) > 200
            or not isinstance(item[1], str)
            or item[1] not in passage_ids
            for item in search_findings
        ):
            raise ValueError(
                "search findings require at most 8 valid facts and context passage IDs"
            )
        writer = copy(self)
        writer._search_findings = tuple((fact, pid) for fact, pid in search_findings)
        writer._search_steps = tuple(search_steps)
        writer._second_look = second_look
        return super(FullAnswerWorkflow, writer).answer_from_context(
            question,
            blocks,
            language=language,
            context_groups=context_groups,
            before_generation=before_generation,
            after_generation=after_generation,
        )

    def _validate_context_group(self, group: SearchContextGroup) -> None:
        if self._native_source is None or (
            group.chunk_index >= len(self._native_chunks)
            or group.text != self._native_source.contextualized_chunk_text(group.chunk_index)
            or group.source_refs != self._native_source.context_refs_for_chunk(group.chunk_index)
            or group.source_block_ids
            != self._native_source.context_block_ids_for_chunk(group.chunk_index)
        ):
            raise WorkflowError("retrieved context differs from the saved Docling chunk")

    def _context_blocks(self, result, blocks):
        if not result.context_groups:
            return tuple(blocks)
        ordered: dict[str, Block] = {}
        for group in result.context_groups:
            self._validate_context_group(group)
            for block_id in group.source_block_ids:
                ordered.setdefault(block_id, self._read_block(block_id))
        for block in blocks:
            ordered.setdefault(block.block_id, block)
        return tuple(ordered.values())

    def _response_model_for(self, blocks):
        return None

    def _findings_for_spans(
        self, blocks: Sequence[Block], spans: Mapping[str, SourceSpan]
    ) -> tuple[tuple[str, str], ...]:
        if not self._search_findings:
            return ()
        passage_by_block = {block.block_id: f"P{block.ordinal}" for block in blocks}
        return tuple(
            (fact, source_id)
            for fact, passage_id in self._search_findings
            for source_id, span in spans.items()
            if passage_by_block.get(span.block_id) == passage_id
        )

    def _messages_with_context_groups(
        self,
        question: str,
        language: Language,
        mode: Mode,
        blocks: Sequence[Block],
        requested_block_id: str | None,
        context_groups: Sequence[SearchContextGroup],
    ) -> tuple[ChatMessage, ...]:
        spans, sources, findings = self._quote_first_context(blocks)
        return quote_first_messages(
            question,
            language,
            sources,
            search_steps=self._search_steps,
            search_findings=findings,
        )

    def _quote_first_context(self, blocks):
        ordinals = {block.block_id: block.ordinal for block in blocks}
        spans = _spans(blocks)
        sources = tuple(
            (sid, span.text, self._section_titles.get(ordinals[span.block_id]))
            for sid, span in spans.items()
        )
        return spans, sources, self._findings_for_spans(blocks, spans)

    def _recover_output_limit(self, error, blocks):
        """A quote-first reply cut at the output limit keeps the quotes it verified."""
        if error.reason != "output_limit":
            raise error
        spans = _spans(blocks)
        extracted, repaired = repair_source_ids(
            parse_truncated_evidence(error.raw_model_output or ""), spans
        )
        verified, deviations = verify_quotes(extracted, spans)
        deviations.extend(repaired)
        if not verified and not self._second_look:
            raise error
        return _TruncatedReply(
            extracted, tuple(verified), tuple(deviations), error.accounting, error
        )

    def _writer_output(
        self, generated, blocks, question, language, before_generation, after_generation
    ):
        if isinstance(generated, _TruncatedReply):
            # Recover with one answer call from the quotes the cut reply verified.
            deviations = [{"type": "quote_first_output_limit", "count": 1}, *generated.deviations]
            step = {
                "step": "truncated",
                "prompt_eval_count": generated.accounting.prompt_eval_count,
                "eval_count": generated.accounting.eval_count,
                "exact_input_tokens": None,
                "deviations": list(deviations),
            }
            if not generated.verified_ids:
                refusal = FullAnswerDraft(
                    status="insufficient_evidence",
                    answer_claims=(),
                    detail_claims=(),
                    limitations=(),
                )
                result = self._maybe_second_look(
                    (generated, refusal, deviations, (step,)),
                    blocks,
                    question,
                    language,
                    before_generation,
                    after_generation,
                )
                if result[1].status == "insufficient_evidence":
                    raise generated.error
                return result
            result = self._answer_from_quotes(
                generated.extracted,
                list(generated.verified_ids),
                _spans(blocks),
                question,
                language,
                before_generation,
                after_generation,
                deviations,
                [step],
            )
            return self._maybe_second_look(
                result, blocks, question, language, before_generation, after_generation
            )
        result = super()._writer_output(
            generated, blocks, question, language, before_generation, after_generation
        )
        if result[1].status == "insufficient_evidence":
            result = (
                result[0],
                result[1],
                result[2],
                (self._writer_step("answer", generated, result[2]),),
            )
        return self._maybe_second_look(
            result, blocks, question, language, before_generation, after_generation
        )

    def _maybe_second_look(
        self, result, blocks, question, language, before_generation, after_generation
    ):
        generated, draft, deviations, steps = result
        if not self._second_look or draft.status != "insufficient_evidence":
            return result
        spans, sources, findings = self._quote_first_context(blocks)
        messages = second_look_messages(
            question,
            language,
            sources,
            self._search_steps,
            findings,
        )
        try:
            budget = budget_for_model(self._model, messages, None, self._budget_config)
            second = self._generate_checked(
                messages, None, budget, before_generation, after_generation
            )
        except (OutputValidationError, ContextBudgetError) as error:
            failed = list(deviations)
            _deviation(failed, "second_look_failed")
            accounting = getattr(error, "accounting", None)
            failure_step = {
                "step": "second_look",
                "prompt_eval_count": accounting.prompt_eval_count if accounting else 0,
                "eval_count": accounting.eval_count if accounting else 0,
                "exact_input_tokens": None,
                "deviations": [{"type": "second_look_failed", "count": 1}],
            }
            return generated, draft, failed, (*steps, failure_step)
        payload, parsed, ids, second_deviations = second_look_draft(second.value, spans, language)
        step = {
            **self._writer_step("second_look", second, second_deviations),
            "prompt_version": SECOND_LOOK_VERSION,
        }
        if payload["status"] != "answered":
            return generated, draft, (*deviations, *second_deviations), (*steps, step)
        final = self._quote_draft(payload, parsed, ids, spans)
        return second, final, (*deviations, *second_deviations), (*steps, step)

    def _answer_from_quotes(
        self,
        extracted,
        extracted_ids,
        spans,
        question,
        language,
        before_generation,
        after_generation,
        prior_deviations,
        steps,
    ):
        """Answer from verified quotes only; citations stay inside those sources."""
        messages = quote_first_messages(
            question,
            language,
            quote_answer_sources(extracted, extracted_ids, spans),
            search_steps=self._search_steps,
            search_findings=(
                tuple(
                    (fact, sid)
                    for fact, sid in self._findings_for_spans(
                        self._store.get_blocks(self.document_id), spans
                    )
                    if sid in extracted_ids
                )
                if self._search_findings
                else ()
            ),
        )
        budget = budget_for_model(self._model, messages, None, self._budget_config)
        generated = self._generate_checked(
            messages, None, budget, before_generation, after_generation
        )
        parsed, repaired = repair_source_ids(parse_quote_first(generated.value), spans)
        answer_ids, deviations = verify_quotes(parsed, spans)
        deviations.extend(repaired)
        verified_ids = [sid for sid in answer_ids if sid in extracted_ids]
        parsed, attributed = attribute_uncited_answer(parsed, verified_ids)
        deviations.extend(attributed)
        payload, draft_deviations = quote_first_draft(
            parsed, verified_ids, spans, extracted_ids=extracted_ids
        )
        deviations.extend(draft_deviations)
        steps.append(self._writer_step("answer", generated, deviations))
        return (
            generated,
            self._quote_draft(payload, parsed, verified_ids, spans),
            (*prior_deviations, *deviations),
            tuple(steps),
        )

    @staticmethod
    def _writer_step(step, generated, deviations):
        return {
            "step": step,
            "prompt_eval_count": generated.stats.prompt_eval_count,
            "eval_count": generated.stats.eval_count,
            "exact_input_tokens": generated.budget.exact_input_tokens,
            "deviations": list(deviations),
        }

    def _output_draft(self, value, blocks):
        spans = _spans(blocks)
        parsed, repaired = repair_source_ids(parse_quote_first(value), spans)
        ids, deviations = verify_quotes(parsed, spans)
        parsed, attributed = attribute_uncited_answer(parsed, ids)
        deviations = [*deviations, *repaired, *attributed]
        payload, draft_deviations = quote_first_draft(parsed, ids, spans)
        return self._quote_draft(payload, parsed, ids, spans), (
            *deviations,
            *draft_deviations,
        )

    def _quote_draft(
        self,
        payload: dict,
        parsed: QuoteFirstParse,
        ids: Sequence[str],
        spans: Mapping[str, SourceSpan],
    ) -> FullAnswerDraft:
        draft = FullAnswerDraft.model_validate(payload, strict=True)
        if draft.answer_claims:
            draft._explanation, draft._explanation_sources = quote_first_explanation(
                parsed, ids, spans
            )
        return draft

    def _verify_output(self, draft, blocks, *, language: Language = "zh-Hant"):
        available = _spans(blocks)
        deviations = list(getattr(draft, "_deviations", ()))
        for item in (
            *getattr(draft, "answer_claims", ()),
            *getattr(draft, "detail_claims", ()),
            *getattr(draft, "requirement_coverage", ()),
        ):
            deviations.extend(getattr(item, "_deviations", ()))
        try:
            draft = FullAnswerDraft.model_validate(draft.model_dump(warnings=False), strict=True)
        except ValidationError as error:
            failure = CitationError("invalid answer draft")
            failure.validation_errors = tuple(
                {"location": list(item["loc"]), "type": item["type"], "message": item["msg"]}
                for item in error.errors(include_input=False)[:20]
            )
            raise failure from None
        except (KeyError, AttributeError, ValueError):
            raise CitationError("citation span was not provided in the context") from None
        return self._verify_full_draft(draft, blocks, deviations, available)

    def _verify_full_draft(self, draft, blocks, deviations, available):
        try:
            ids = [claim.claim_id for claim in (*draft.answer_claims, *draft.detail_claims)]
            out_of_order = sum(cid != f"C{i}" for i, cid in enumerate(ids, 1))
            if out_of_order:
                deviations.append({"type": "claim_id_order", "count": out_of_order})
            removed = 0
            duplicate_claims = 0
            unique: dict[tuple, str] = {}
            remapped: dict[str, str] = {}
            direct, details, support = [], [], []
            for index, claim in enumerate((*draft.answer_claims, *draft.detail_claims), 1):
                key = (
                    re.sub(r"\s+", " ", claim.text).strip(),
                    tuple(sorted({citation.source_id for citation in claim.citations})),
                    claim.support,
                    claim.inference_basis,
                )
                if key in unique:
                    duplicate_claims += 1
                    remapped[claim.claim_id] = unique[key]
                    continue
                unique[key] = f"C{len(unique) + 1}"
                remapped[claim.claim_id] = unique[key]
                (direct if index <= len(draft.answer_claims) else details).append(
                    claim.model_copy(update={"claim_id": unique[key]})
                )
                support.append(claim.support)
            coverage = tuple(
                item.model_copy(
                    update={
                        "claim_ids": tuple(dict.fromkeys(remapped[cid] for cid in item.claim_ids))
                    }
                )
                for item in draft.requirement_coverage
            )

            # model_copy does not validate: rerun the full contract after remapping.
            draft = FullAnswerDraft.model_validate(
                {
                    **draft.model_dump(),
                    "answer_claims": tuple(direct),
                    "detail_claims": tuple(details),
                    "requirement_coverage": tuple(item.model_dump() for item in coverage),
                },
                strict=True,
            )
            coverage = draft.requirement_coverage

            def span_claim(claim, *, count_duplicates=True):
                nonlocal removed
                source_ids = list(dict.fromkeys(citation.source_id for citation in claim.citations))
                if count_duplicates:
                    removed += len(claim.citations) - len(source_ids)
                return SpanClaimDraft(
                    text=claim.text,
                    citations=tuple(
                        SpanCitationDraft(span_id=available[source_id].span_id)
                        for source_id in source_ids
                    ),
                )

            answer_claims = tuple(span_claim(claim) for claim in direct)
            detail_claims = tuple(span_claim(claim) for claim in details)
            claims = answer_claims + detail_claims
            bases = tuple(
                span_claim(
                    claim.model_copy(update={"text": claim.inference_basis}), count_duplicates=False
                )
                if claim.inference_basis is not None
                else None
                for claim in (*direct, *details)
            )
            mapped = _VerifiedAnswerSpanDraft(
                status="answered" if claims else "insufficient_evidence",
                claims=claims,
                limitations=draft.limitations,
            )
        except ValidationError as error:
            failure = CitationError("invalid answer draft")
            failure.validation_errors = tuple(
                {"location": list(item["loc"]), "type": item["type"], "message": item["msg"]}
                for item in error.errors(include_input=False)[:20]
            )
            raise failure from None
        except (KeyError, AttributeError, ValueError):
            raise CitationError("citation span was not provided in the context") from None
        verified = validate_span_claims(self._store, self.document_id, mapped, blocks)
        verified_bases = iter(
            validate_span_claims(
                self._store,
                self.document_id,
                _VerifiedAnswerSpanDraft(
                    status="answered" if any(bases) else "insufficient_evidence",
                    claims=tuple(basis for basis in bases if basis is not None),
                    limitations=(),
                ),
                blocks,
            )
        )
        verified = tuple(
            claim.model_copy(update={"claim_id": draft_claim.claim_id})
            for claim, draft_claim in zip(verified, (*direct, *details), strict=True)
        )
        answer_count = len(answer_claims)
        return verified, {
            "answer_claims": verified[:answer_count],
            "detail_claims": verified[answer_count:],
            "citation_duplicates_removed": removed,
            "claim_duplicates_removed": duplicate_claims,
            "output_deviations": tuple(deviations),
            "requirement_coverage": coverage,
            "writer_budget_version": WRITER_BUDGET_VERSION,
            "claim_support": tuple(support),
            "claim_inference_basis": tuple(
                next(verified_bases) if basis is not None else None for basis in bases
            ),
        }
