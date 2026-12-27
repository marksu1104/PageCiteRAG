"""Persist Docling's native PDF sources through the existing SQLite document store.

The SQLite units are native text items or structured tables. Their character offsets
refer to saved native content, while PDF page and bbox provenance is stored separately.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from page_cite_rag.docling_adapter import (
    ADAPTER_VERSION,
    ADAPTER_VERSIONS,
    DoclingSourceStore,
)
from page_cite_rag.docling_source import body_source_refs, is_layout_furniture, read_native_item
from page_cite_rag.embedding import DEFAULT_MODEL_DIR
from page_cite_rag.models import Block, DocumentMetadata, ParsedUnit
from page_cite_rag.source_outline import OUTLINE_KIND, SourceOutline, SourceSection
from page_cite_rag.store import SQLiteDocumentStore, StoreError

SOURCE_KIND = "docling-native-document-v1"
# Docling joins words broken across lines in body text but not inside table cells
# ("tele- work"), which hides table text from search. Recorded in the parser version and in
# the saved document so reloads reproduce the coverage record.
TABLE_JOIN_VERSION = "table-line-break-join/v1"
NORMALIZATION_KEY = "page_cite_rag_normalization"
_CELL_LINE_BREAK = re.compile(r"\b([^\W\d_]+)- ([^\W\d_]+)\b")
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def join_table_line_breaks(document) -> int:
    """Join words a table cell broke across lines, decided by the document's own words.

    A joined form used elsewhere in the document ("telework") is joined; a hyphenated form
    used elsewhere ("non-executive") keeps its hyphen without the line-break space; any
    other pair is left exactly as Docling extracted it. Returns the number of joins.
    """
    vocabulary: Counter[str] = Counter()
    for item in document.texts:
        vocabulary.update(word.casefold() for word in _WORD.findall(item.text or ""))
    cells = [cell for table in document.tables for cell in table.data.table_cells]
    for cell in cells:
        vocabulary.update(word.casefold() for word in _WORD.findall(cell.text or ""))
    joins = 0

    def join(match: re.Match) -> str:
        nonlocal joins
        left, right = match.group(1), match.group(2)
        joined, hyphenated = (left + right).casefold(), f"{left}-{right}".casefold()
        if vocabulary[joined] and vocabulary[joined] >= vocabulary[hyphenated]:
            joins += 1
            return left + right
        if vocabulary[hyphenated]:
            joins += 1
            return f"{left}-{right}"
        return match.group(0)

    for cell in cells:
        if cell.text:
            cell.text = _CELL_LINE_BREAK.sub(join, cell.text)
    return joins


# PDF text extraction joins wrapped lines with a space, which in Chinese or Japanese text
# splits a word ("失 溫"); those scripts put no spaces between characters, so a single space
# between two such characters is removed from saved text and search chunks alike.
CJK_JOIN_VERSION = "cjk-line-break-join/v1"
CJK_COMPATIBILITY_VERSION = "cjk-compat/v1"
_CJK = (
    "\u2e80-\u2fff\u3000-\u303f\u3040-\u30ff\u3100-\u312f\u3200-\u32ff\u3400-\u4dbf"
    "\u4e00-\u9fff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef"
)
_CJK_LINE_BREAK = re.compile(f"(?<=[{_CJK}]) (?=[{_CJK}])")


def join_cjk_line_breaks(document) -> int:
    """Remove line-wrap spaces between two CJK characters; returns the number removed."""
    joins = 0

    def join(text: str) -> str:
        nonlocal joins
        joined, count = _CJK_LINE_BREAK.subn("", text)
        joins += count
        return joined

    for item in document.texts:
        if item.text:
            item.text = join(item.text)
        # The original keeps any list marker; it must still end with the saved text.
        if getattr(item, "orig", None):
            item.orig = _CJK_LINE_BREAK.sub("", item.orig)
    for table in document.tables:
        for cell in table.data.table_cells:
            if cell.text:
                cell.text = join(cell.text)
    return joins


def normalize_cjk_compatibility_chars(document) -> int:
    """Normalize extracted CJK radicals/compatibility glyphs to their unified forms.

    This is deliberately narrower than applying NFKC to all text: ordinary full-width
    punctuation, superscripts, and other compatibility characters remain untouched.
    The selected mappings are one code point to one code point, so stored character
    offsets remain stable. The original PDF and its hash remain the citation authority.
    """
    normalized = 0

    def normalize(text: str) -> str:
        nonlocal normalized
        output = []
        for char in text:
            codepoint = ord(char)
            if not (0x2E80 <= codepoint <= 0x2FDF or 0xF900 <= codepoint <= 0xFAFF):
                output.append(char)
                continue
            name = unicodedata.name(char, "")
            if "RADICAL" not in name and "CJK COMPATIBILITY IDEOGRAPH" not in name:
                output.append(char)
                continue
            candidate = unicodedata.normalize("NFKC", char)
            if (
                len(candidate) == 1
                and unicodedata.category(candidate) == "Lo"
                and 0x3400 <= ord(candidate) <= 0x9FFF
            ):
                output.append(candidate)
                normalized += 1
            else:
                output.append(char)
        return "".join(output)

    for item in document.texts:
        if item.text:
            item.text = normalize(item.text)
        if isinstance(getattr(item, "orig", None), str):
            item.orig = normalize(item.orig)
    for table in document.tables:
        for cell in table.data.table_cells:
            if cell.text:
                cell.text = normalize(cell.text)
    return normalized


_SOURCE_VERSION = "docling-native-document/v2"
DEFAULT_ARTIFACTS = Path("models/docling-pinned")
_MODEL_HASHES = {
    "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c",
    "2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9",
}
_MODEL_CONFIG_HASHES = {
    "docling-project--docling-layout-heron/config.json": "fdea30805ce2f5666b147fca941dcdd27ad468e27d6ed21902207d3da056a97d",  # noqa: E501
    "docling-project--docling-layout-heron/preprocessor_config.json": "cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",  # noqa: E501
    "docling-project--docling-models/model_artifacts/tableformer/accurate/tm_config.json": "984e122ceb8ccf84d84c9d2882f6f2302a44b4f1e577babd6289892c36f3cffd",  # noqa: E501
}


class DoclingDocumentError(ValueError):
    """A Docling source, local dependency, or saved source contract is invalid."""


def has_native_source(store: SQLiteDocumentStore, document_id: str) -> bool:
    """Distinguish the product's saved Docling document from a Docling parser adapter."""
    return store.get_retrieval_manifest(document_id, SOURCE_KIND) is not None


@dataclass(frozen=True)
class DoclingDocumentBundle:
    metadata: DocumentMetadata
    source: DoclingSourceStore
    blocks: tuple[Block, ...]
    document: dict
    chunks: list[dict]
    coverage: dict
    outline: SourceOutline | None

    def source_manifests(self) -> dict[str, str]:
        payload = {
            "version": _SOURCE_VERSION,
            "source_sha256": self.metadata.source_sha256,
            "source_name": self.metadata.source_name,
            "page_count": self.metadata.page_count,
            "parser_version": self.metadata.parser_version,
            "document": self.document,
            "chunks": self.chunks,
            "coverage": self.coverage,
        }
        manifests = {SOURCE_KIND: json.dumps(payload, ensure_ascii=False, sort_keys=True)}
        if self.outline is not None:
            manifests[OUTLINE_KIND] = self.outline.model_dump_json()
        return manifests

    def units(self) -> list[ParsedUnit]:
        units = [
            self.source.get_unit(self.metadata.document_id, block.unit_index)
            for block in self.blocks
        ]
        if any(unit is None for unit in units):
            raise DoclingDocumentError("native source unit is missing")
        return units

    def block_factory(self, _document: DocumentMetadata, unit: ParsedUnit, ordinal: int):
        block = self.blocks[ordinal - 1]
        if block.unit_index != unit.unit_index:
            raise DoclingDocumentError("native source unit order changed")
        yield block


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _outline(source: DoclingSourceStore, chunks: list[dict], metadata: DocumentMetadata):
    blocks = source.get_blocks(metadata.document_id)
    if not blocks:
        return None
    titles: dict[str, str | None] = {}
    for index, entry in enumerate(chunks):
        headings = entry.get("chunk", {}).get("meta", {}).get("headings") or []
        title = headings[-1].strip()[:512] if headings and isinstance(headings[-1], str) else None
        for block_id in source.chunk_block_ids[index]:
            titles.setdefault(block_id, title)
    groups: list[tuple[str | None, int, int]] = []
    for block in blocks:
        title = titles.get(block.block_id)
        if groups and groups[-1][0] == title:
            groups[-1] = (title, groups[-1][1], block.ordinal)
        else:
            groups.append((title, block.ordinal, block.ordinal))
    return SourceOutline(
        document_id=metadata.document_id,
        source_sha256=metadata.source_sha256,
        origin="docling_headings",
        block_count=len(blocks),
        sections=tuple(
            SourceSection(
                section_id=f"section:{index:04d}",
                title=title,
                start_ordinal=start,
                end_ordinal=end,
            )
            for index, (title, start, end) in enumerate(groups)
        ),
    )


def bundle_from_native(
    document: dict,
    chunks: list[dict],
    *,
    source_sha256: str,
    source_name: str,
    page_count: int,
    parser_version: str,
    language: str | None = None,
    usage_scope: str = "not-recorded",
) -> DoclingDocumentBundle:
    """Validate a native capture before inserting it; no PDF bytes are needed on reload."""
    if not isinstance(parser_version, str) or not parser_version:
        raise DoclingDocumentError("Docling parser version is missing")
    for entry in chunks:
        if not isinstance(entry, dict) or entry.get("profile", parser_version) != parser_version:
            raise DoclingDocumentError("Docling chunk parser profile changed")
    if "docling-native-item-or-cell/v1" in parser_version:
        raise DoclingDocumentError("old cell-mapped Docling sources must be re-ingested")
    source_order = body_source_refs(document)
    source_rank = {ref: rank for rank, ref in enumerate(source_order)}
    chunks = [{**entry, "profile": parser_version} for entry in chunks]
    for entry in chunks:
        chunk = entry.get("chunk")
        meta = chunk.get("meta") if isinstance(chunk, dict) else None
        refs = meta.get("doc_items") if isinstance(meta, dict) else None
        if (
            not isinstance(refs, list)
            or not refs
            or any(
                not isinstance(item, dict) or not isinstance(item.get("self_ref"), str)
                for item in refs
            )
        ):
            raise DoclingDocumentError("Docling chunk source refs are missing or invalid")
    useful_chunks = []
    for entry in chunks:
        refs = [item["self_ref"] for item in entry["chunk"]["meta"]["doc_items"]]
        furniture_refs = [ref for ref in refs if is_layout_furniture(document, ref)]
        if furniture_refs and len(furniture_refs) != len(refs):
            raise DoclingDocumentError("Docling merged page furniture with readable source items")
        # A chunk can hold nothing but an undecoded formula: no text to search or cite.
        items = [read_native_item(document, ref, page_count=page_count) for ref in refs]
        readable = any(i["saved_item_text"] is not None or i["table"] is not None for i in items)
        if not furniture_refs and readable:
            useful_chunks.append(entry)
    chunks = useful_chunks
    if not chunks:
        raise DoclingDocumentError("Docling found no searchable non-furniture chunks")
    indexed_chunks = list(enumerate(chunks))
    indexed_chunks.sort(
        key=lambda pair: (
            min(
                (
                    source_rank.get(item["self_ref"], len(source_rank))
                    for item in pair[1]["chunk"]["meta"]["doc_items"]
                ),
                default=len(source_rank),
            ),
            pair[0],
        )
    )
    chunks = [entry for _, entry in indexed_chunks]
    included_order = tuple(ref for ref in source_order if not is_layout_furniture(document, ref))
    source = DoclingSourceStore(
        document,
        chunks,
        source_sha256=source_sha256,
        source_name=source_name,
        page_count=page_count,
        source_order=included_order,
        adapter_version=next(
            (version for version in ADAPTER_VERSIONS if version in parser_version), ADAPTER_VERSION
        ),
    )
    if any(not isinstance(entry.get("search_text"), str) for entry in chunks):
        raise DoclingDocumentError("Docling chunk search text is missing")
    chunk_refs = {ref for refs in source.chunk_native_refs for ref in refs}
    linked_caption_refs = {
        caption_ref
        for ref in chunk_refs
        for caption_ref in read_native_item(document, ref, page_count=page_count)["caption_refs"]
    }
    covered = chunk_refs | linked_caption_refs
    body_refs = set(source_order)
    missing: list[str] = []
    unsupported: list[str] = []
    excluded: list[dict[str, str]] = []
    for collection in ("texts", "tables", "pictures", "key_value_items", "form_items"):
        for item in document.get(collection, []):
            ref = item.get("self_ref") if isinstance(item, dict) else None
            if not isinstance(ref, str):
                raise DoclingDocumentError("native item identity is missing")
            native = read_native_item(document, ref, page_count=page_count)
            if native["saved_item_text"] is None and native["table"] is None:
                unsupported.append(ref)
            elif is_layout_furniture(document, ref):
                excluded.append({"ref": ref, "reason": "docling_page_furniture"})
            elif ref in body_refs and ref not in covered:
                missing.append(ref)
            elif ref not in body_refs and ref not in covered:
                excluded.append({"ref": ref, "reason": "not_in_docling_body_tree"})
    if missing:
        labels: dict[str, int] = {}
        for ref in missing:
            item = read_native_item(document, ref, page_count=page_count)
            label = str(item["kind"])
            labels[label] = labels.get(label, 0) + 1
        raise DoclingDocumentError(
            f"Docling chunks omitted {len(missing)} readable native items: "
            f"{', '.join(missing[:5])}; kinds={labels}"
        )
    metadata = DocumentMetadata(
        document_id=source.document_id,
        source_sha256=source_sha256,
        source_name=source_name,
        media_type="application/pdf",
        parser_name="docling",
        parser_version=parser_version,
        language=language,
        usage_scope=usage_scope,
        page_count=page_count,
    )
    coverage = {
        "readable_source_units": len(source.get_blocks(metadata.document_id)),
        "unsupported_native_refs": unsupported,
        "excluded_native_refs": excluded,
        "linked_caption_refs": sorted(linked_caption_refs),
        "source_order": (
            "docling-body-children/v1"
            if isinstance(document.get("body"), dict)
            and isinstance(document["body"].get("children"), list)
            else "legacy-collection-order-fallback"
        ),
        **(
            {
                key: normalization[key]
                for key in (
                    "table_cell_line_break_joins",
                    "cjk_line_break_joins",
                    "cjk_compatibility_normalizations",
                )
                if key in normalization
            }
            if isinstance(normalization := document.get(NORMALIZATION_KEY), dict)
            else {}
        ),
        "chunk_count": len(chunks),
        "recovered_search_windows": sum(
            entry.get("origin") in {"native-item-recovery-v2", "native-table-recovery-v2"}
            for entry in chunks
        ),
    }
    return DoclingDocumentBundle(
        metadata=metadata,
        source=source,
        blocks=tuple(source.get_blocks(metadata.document_id)),
        document=document,
        chunks=chunks,
        coverage=coverage,
        outline=_outline(source, chunks, metadata),
    )


def _check_local_models(directory: Path) -> dict[str, str]:
    if directory.is_symlink() or not directory.is_dir():
        raise DoclingDocumentError("provide a prepared local Docling model directory")
    hashes: dict[str, str] = {}
    for path in directory.rglob("*.safetensors"):
        if path.is_symlink():
            raise DoclingDocumentError("Docling model artifacts may not be symlinks")
        hashes[str(path.relative_to(directory))] = _sha256_file(path)
    if not _MODEL_HASHES.issubset(hashes.values()):
        raise DoclingDocumentError("prepared Docling layout and table model hashes are missing")
    for name, expected in _MODEL_CONFIG_HASHES.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or _sha256_file(path) != expected:
            raise DoclingDocumentError("prepared Docling model configuration changed")
    return hashes


def prepare_models(directory: Path = DEFAULT_ARTIFACTS) -> dict:
    """Explicitly fetch only pinned public Docling layout and table assets."""
    from huggingface_hub import snapshot_download

    if directory.is_symlink():
        raise DoclingDocumentError("Docling model destination may not be a symlink")
    destinations = (
        (
            "docling-project/docling-layout-heron",
            "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8",
            ("config.json", "preprocessor_config.json", "model.safetensors"),
        ),
        (
            "docling-project/docling-models",
            "fc0f2d45e2218ea24bce5045f58a389aed16dc23",
            (
                "model_artifacts/tableformer/accurate/tm_config.json",
                "model_artifacts/tableformer/accurate/tableformer_accurate.safetensors",
            ),
        ),
    )
    for repository, revision, files in destinations:
        target = directory / repository.replace("/", "--")
        if target.is_symlink():
            raise DoclingDocumentError("Docling model destination may not be a symlink")
        snapshot_download(
            repo_id=repository,
            revision=revision,
            local_dir=target,
            allow_patterns=list(files),
            max_workers=2,
        )
    hashes = _check_local_models(directory)
    return {"artifacts_path": str(directory), "weight_sha256": hashes}


def _text_search_windows(text: str, headings: tuple[str, ...], tokenizer) -> list[tuple[str, str]]:
    """Split one saved text item without exceeding the full search-input budget."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        raise DoclingDocumentError("a readable text item produced no search tokens")
    prefix = "\n".join(headings)
    prefix_tokens = len(tokenizer.encode(prefix, add_special_tokens=False)) if prefix else 0
    available = min(400, 512 - prefix_tokens)
    if available < 1:
        raise DoclingDocumentError("recovered heading path exceeds the search chunk budget")

    windows = []
    start = 0
    while start < len(tokens):
        size = min(available, len(tokens) - start)
        while size:
            body = tokenizer.decode(tokens[start : start + size]).strip()
            search_text = "\n".join((prefix, body)) if prefix else body
            if body and len(tokenizer.encode(search_text, add_special_tokens=False)) <= 512:
                windows.append((body, "native-item-recovery-v2"))
                start += size
                break
            size -= 1
        if not size:
            raise DoclingDocumentError("a recovered text window exceeds the search chunk budget")
    return windows


def _recover_omitted_items(
    document: dict, chunks: list[dict], *, page_count: int, tokenizer
) -> int:
    """Keep native readable items searchable when HybridChunker skips them.

    These windows navigate to the complete saved native item/table; their text
    search text is never used as a quotation or claimed to be PDF character offsets.
    """
    covered = {item["self_ref"] for entry in chunks for item in entry["chunk"]["meta"]["doc_items"]}
    source_order = body_source_refs(document)
    items_by_ref = {
        item["self_ref"]: item
        for collection in ("texts", "tables", "key_value_items", "form_items")
        for item in document.get(collection, [])
        if isinstance(item, dict) and isinstance(item.get("self_ref"), str)
    }
    heading_paths: dict[str, tuple[str, ...]] = {}
    headings: list[str] = []
    for ref in source_order:
        item = items_by_ref.get(ref)
        if item is None:
            continue
        if item.get("label") == "section_header":
            title = item.get("text")
            if isinstance(title, str) and title.strip():
                level = item.get("level", 1)
                level = level if type(level) is int and level > 0 else 1
                headings[:] = headings[: level - 1]
                headings.append(title.strip())
        heading_paths[ref] = tuple(headings)

    recovered = 0
    for ref in source_order:
        if ref in covered:
            continue
        if is_layout_furniture(document, ref):
            continue
        item = items_by_ref.get(ref)
        if item is None:
            continue
        native = read_native_item(
            document, ref, page_count=page_count, include_enumerated_marker=True
        )
        path = heading_paths.get(ref, ())
        source_text = native["saved_item_text"]
        if native["table"] is None and source_text is not None and source_text.strip():
            windows = _text_search_windows(source_text, path, tokenizer)
        elif native["table"] is not None:
            table = native["table"]
            header_cells = [cell for cell in table["cells"] if cell["column_header"]]
            header_end = max((cell["row_end"] for cell in header_cells), default=0)
            prefix = [*path, f"Table ({table['rows']} rows, {table['columns']} columns)"]
            prefix.extend(
                f"Column header [rows {cell['row_start']}–{cell['row_end']}; "
                f"columns {cell['column_start']}–{cell['column_end']}]: {cell['text']}"
                for cell in header_cells
                if cell["text"].strip()
            )
            if len(tokenizer.encode("\n".join(prefix), add_special_tokens=False)) > 400:
                raise DoclingDocumentError("recovered table headers exceed the search chunk budget")
            row_lines = []
            for row in range(header_end, table["rows"]):
                cells = [
                    cell
                    for cell in table["cells"]
                    if cell["row_start"] <= row < cell["row_end"] and not cell["column_header"]
                ]
                if not cells:
                    continue
                row_lines.append(
                    "Row "
                    + str(row)
                    + ": "
                    + " | ".join(
                        f"columns {cell['column_start']}–{cell['column_end']}: {cell['text']}"
                        for cell in sorted(cells, key=lambda cell: cell["column_start"])
                    )
                )
            if not row_lines:
                row_lines = [
                    f"Cell rows {cell['row_start']}–{cell['row_end']}, "
                    f"columns {cell['column_start']}–{cell['column_end']}: {cell['text']}"
                    for cell in table["cells"]
                    if cell["text"].strip()
                ]

            windows = []
            current: list[str] = []
            for row_line in row_lines:
                candidate = "\n".join([*prefix, *current, row_line])
                if len(tokenizer.encode(candidate, add_special_tokens=False)) <= 400:
                    current.append(row_line)
                    continue
                if not current:
                    raise DoclingDocumentError(
                        "a recovered table row exceeds the search chunk budget"
                    )
                windows.append(("\n".join([*prefix, *current]), "native-table-recovery-v2"))
                current = [row_line]
                row_window = "\n".join([*prefix, *current])
                if len(tokenizer.encode(row_window, add_special_tokens=False)) > 400:
                    raise DoclingDocumentError(
                        "a recovered table row exceeds the search chunk budget"
                    )
            if current:
                windows.append(("\n".join([*prefix, *current]), "native-table-recovery-v2"))
        else:
            continue

        for window, origin in windows:
            search_text = (
                window if origin == "native-table-recovery-v2" else "\n".join((*path, window))
            )
            token_count = len(tokenizer.encode(search_text, add_special_tokens=False))
            if token_count > 512:
                raise DoclingDocumentError("recovered search chunk exceeds 512 tokens")
            chunks.append(
                {
                    "chunk": {
                        "text": window,
                        "meta": {"doc_items": [{"self_ref": ref}], "headings": list(path)},
                    },
                    "search_text": search_text,
                    "search_tokens": token_count,
                    "origin": origin,
                }
            )
            recovered += 1
        covered.add(ref)
    return recovered


def convert_pdf(
    path: Path,
    *,
    artifacts: Path,
    tokenizer_dir: Path = DEFAULT_MODEL_DIR,
    language: str | None = None,
    usage_scope: str = "not-recorded",
) -> DoclingDocumentBundle:
    """Convert a local text PDF with locked, offline Docling components."""
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise DoclingDocumentError("provide a local PDF file")
    _check_local_models(artifacts)
    tokenizer_file = tokenizer_dir / "tokenizer.json"
    from page_cite_rag.embedding import MODEL_FILES

    tokenizer_sha256 = MODEL_FILES["tokenizer.json"][1]
    if (
        tokenizer_dir.is_symlink()
        or not tokenizer_file.is_file()
        or _sha256_file(tokenizer_file) != tokenizer_sha256
    ):
        raise DoclingDocumentError("prepared local Qwen tokenizer is missing")
    source_sha256 = _sha256_file(path)
    try:
        versions = {name: version(name) for name in ("docling", "docling-core", "transformers")}
    except PackageNotFoundError as exc:
        raise DoclingDocumentError("install the optional Docling parser environment") from exc
    for key, value in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "DOCLING_DEVICE": "cpu",
        "DOCLING_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    }.items():
        os.environ[key] = value
    from docling.chunking import HybridChunker
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    options = PdfPipelineOptions(
        artifacts_path=artifacts,
        do_ocr=False,
        do_table_structure=True,
        enable_remote_services=False,
        allow_external_plugins=False,
        generate_page_images=False,
        generate_picture_images=False,
        generate_table_images=False,
        accelerator_options=AcceleratorOptions(num_threads=2, device=AcceleratorDevice.CPU),
    )
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )
    result = converter.convert(path)
    if result.status != ConversionStatus.SUCCESS:
        raise DoclingDocumentError("Docling could not completely parse this PDF")
    # Before chunking, so search chunks and stored table blocks carry the same text.
    table_joins = join_table_line_breaks(result.document)
    cjk_joins = join_cjk_line_breaks(result.document)
    cjk_compatibility_normalizations = normalize_cjk_compatibility_chars(result.document)
    page_count = len(result.document.pages)
    if page_count < 1 or _sha256_file(path) != source_sha256:
        raise DoclingDocumentError("PDF changed during conversion or has no pages")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=496),
        merge_peers=True,
        repeat_table_header=True,
    )
    chunks = []
    for chunk in chunker.chunk(result.document):
        search_text = chunker.contextualize(chunk)
        token_count = len(tokenizer.encode(search_text, add_special_tokens=False))
        if token_count > 512:
            raise DoclingDocumentError("Docling search chunk exceeds 512 tokens")
        chunks.append(
            {
                "chunk": chunk.model_dump(mode="json", by_alias=True),
                "search_text": search_text,
                "search_tokens": token_count,
            }
        )
    document = result.document.export_to_dict()
    document[NORMALIZATION_KEY] = {
        "version": f"{TABLE_JOIN_VERSION};{CJK_JOIN_VERSION};{CJK_COMPATIBILITY_VERSION}",
        "table_cell_line_break_joins": table_joins,
        "cjk_line_break_joins": cjk_joins,
        "cjk_compatibility_normalizations": cjk_compatibility_normalizations,
    }
    _recover_omitted_items(document, chunks, page_count=page_count, tokenizer=tokenizer)
    if not chunks:
        raise DoclingDocumentError("Docling found no readable chunks")
    parser_version = (
        f"docling-{versions['docling']};core-{versions['docling-core']};"
        f"hybrid-496;tok-{tokenizer_sha256[:16]};{ADAPTER_VERSION};{TABLE_JOIN_VERSION};"
        f"{CJK_JOIN_VERSION};{CJK_COMPATIBILITY_VERSION}"
    )
    return bundle_from_native(
        document,
        chunks,
        source_sha256=source_sha256,
        source_name=path.name,
        page_count=page_count,
        parser_version=parser_version,
        language=language,
        usage_scope=usage_scope,
    )


def load_bundle(store: SQLiteDocumentStore, document_id: str) -> DoclingDocumentBundle:
    record = store.get_document(document_id)
    if record is None or record.parser_name != "docling":
        raise DoclingDocumentError("the requested document is not a Docling source")
    raw = store.get_retrieval_manifest(document_id, SOURCE_KIND)
    if raw is None:
        raise StoreError("saved Docling native source is missing")
    payload = json.loads(raw)
    if payload.get("version") != _SOURCE_VERSION:
        raise StoreError("saved Docling source needs re-ingestion with the current source mapper")
    bundle = bundle_from_native(
        payload["document"],
        payload["chunks"],
        source_sha256=record.source_sha256,
        source_name=record.source_name,
        page_count=record.page_count,
        parser_version=record.parser_version,
        language=record.language,
        usage_scope=record.usage_scope,
    )
    recorded_coverage = payload.get("coverage")
    if (
        bundle.metadata.document_id != record.document_id
        or not isinstance(recorded_coverage, dict)
        or any(bundle.coverage.get(key) != value for key, value in recorded_coverage.items())
    ):
        raise StoreError("saved Docling source identity or coverage changed")
    saved = store.get_blocks(document_id)
    if saved != bundle.source.get_blocks(document_id):
        raise StoreError("saved Docling blocks differ from the native source")
    return bundle
