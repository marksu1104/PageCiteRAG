from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess

import pytest
from pydantic import ValidationError

from page_cite_rag.cli import main
from page_cite_rag.ingest import DocumentIngestError, prepare_source
from page_cite_rag.models import DocumentMetadata, ParsedUnit
from page_cite_rag.store import SQLiteDocumentStore, StoreError
from page_cite_rag.text import MAX_BLOCK_CHARS, iter_blocks


@pytest.mark.parametrize(
    "phrase", ["檢索需要保留數字、條件與否定。", "Preserve numbers and conditions. "]
)
def test_token_chunks_cover_source_and_have_versioned_identity(tmp_path, phrase):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    from page_cite_rag.ingest import prepare_source
    from page_cite_rag.store import SQLiteDocumentStore
    from page_cite_rag.text import TokenBlockFactory

    text = (phrase * 180) + "\n最後一行。\n"
    tokenizer = Tokenizer(models.WordLevel({c: i + 1 for i, c in enumerate(sorted(set(text)))}))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    source = tmp_path / "source.txt"
    source.write_text(text, encoding="utf-8", newline="")
    original = prepare_source(source)
    chunker = TokenBlockFactory(tmp_path)
    prepared = prepare_source(source, chunker=chunker)
    assert original.document.document_id != prepared.document.document_id
    store = SQLiteDocumentStore(tmp_path / "chunks.sqlite3")
    first = store.ingest(
        prepared.document, prepared.iter_units(), block_factory=prepared.block_factory
    )
    second = store.ingest(
        prepared.document, prepared.iter_units(), block_factory=prepared.block_factory
    )
    assert not first.duplicate and second.duplicate
    blocks = store.get_blocks(prepared.document.document_id)
    covered = set()
    for block in blocks:
        assert text[block.char_start : block.char_end] == block.text
        assert len(tokenizer.encode(block.text).ids) <= 512
        covered.update(range(block.char_start, block.char_end))
    assert covered == set(range(len(text)))
    assert len(blocks) > 1
    assert (
        TokenBlockFactory(tmp_path, max_tokens=256).bind_document(original.document).document_id
        != prepared.document.document_id
    )


def test_chunked_parser_identity_fits_document_metadata_and_is_stable(tmp_path):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    from page_cite_rag.models import DocumentMetadata
    from page_cite_rag.text import TokenBlockFactory

    tokenizer = Tokenizer(models.WordLevel({"sample": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    document = DocumentMetadata(
        document_id="a" * 64,
        source_sha256="b" * 64,
        source_name="sample.pdf",
        media_type="application/pdf",
        parser_name="pdfplumber",
        parser_version=(
            "pdfplumber-0.11.10;extract-v2;use-text-flow-false;"
            "x-tolerance-ratio-0.15;y-tolerance-3;layout-false"
        ),
        page_count=1,
    )
    chunker = TokenBlockFactory(tmp_path)

    bound = chunker.bind_document(document)

    assert len(bound.parser_version) <= 160
    assert bound.parser_version.startswith("pdfplumber-p")
    assert chunker.bind_document(bound) == bound
    assert TokenBlockFactory(tmp_path, max_tokens=256).bind_document(document).document_id != (
        bound.document_id
    )


def _write_two_page_pdf(path, text_stream=None) -> None:
    if text_stream is None:
        text_stream = b"BT /F1 12 Tf 72 720 Td (English PDF page one.) Tj ET\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << >> /Contents 7 0 R >>"
        ),
        (
            f"<< /Length {len(text_stream)} >>\nstream\n".encode("ascii")
            + text_stream
            + b"endstream"
        ),
        b"<< /Length 0 >>\nstream\n\nendstream",
    ]

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_number, payload in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode("ascii"))
        pdf.extend(payload)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(b"xref\n0 8\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (f"trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n").encode("ascii")
    )
    path.write_bytes(pdf)


@pytest.mark.parametrize(
    ("suffix", "expected_media_type", "expected_parser"),
    [
        (".txt", "text/plain", "plain_text"),
        (".md", "text/markdown", "markdown"),
        (".markdown", "text/markdown", "markdown"),
    ],
)
def test_text_ingestion_preserves_source_and_block_offsets(
    tmp_path, suffix, expected_media_type, expected_parser
) -> None:
    source_text = "Heading\r\n\r\nEnglish and 中文.\r\nSecond detail.\r\n\r\nFinal paragraph."
    source = tmp_path / f"sample{suffix}"
    source.write_bytes(source_text.encode("utf-8"))
    prepared = prepare_source(source, language="zh-Hant+en", usage_scope="synthetic-test")
    database = tmp_path / "documents.sqlite3"
    store = SQLiteDocumentStore(database)

    result = store.ingest(prepared.document, prepared.iter_units())
    reopened_store = SQLiteDocumentStore(database)
    stored_document = reopened_store.get_document(prepared.document.document_id)
    unit = reopened_store.get_unit(prepared.document.document_id, 1)
    blocks = reopened_store.get_blocks(prepared.document.document_id)

    assert result.document.status == "ready"
    assert result.duplicate is False
    assert stored_document is not None
    assert stored_document.media_type == expected_media_type
    assert stored_document.parser_name == expected_parser
    assert stored_document.language == "zh-Hant+en"
    assert stored_document.usage_scope == "synthetic-test"
    normalized_text = source_text.replace("\r\n", "\n").replace("\r", "\n")
    assert unit is not None and unit.text == normalized_text
    assert [block.line_start for block in blocks] == [1, 3, 6]
    assert [block.line_end for block in blocks] == [1, 4, 6]
    assert all(normalized_text[block.char_start : block.char_end] == block.text for block in blocks)

    duplicate = reopened_store.ingest(prepared.document, prepared.iter_units())
    assert duplicate.duplicate is True
    assert reopened_store.count_documents() == 1
    assert len(reopened_store.get_blocks(prepared.document.document_id)) == 3
    assert prepared.document.parser_version == "utf8-paragraph-v3"


@pytest.mark.parametrize("suffix", [".txt", ".md"])
def test_long_single_newline_paragraphs_are_split_with_exact_offsets(tmp_path, suffix):
    source_text = "\n".join(f"Paragraph {index}: " + ("detail " * 20) for index in range(30))
    source = tmp_path / f"long{suffix}"
    source.write_text(source_text, encoding="utf-8", newline="")
    prepared = prepare_source(source)
    unit = next(prepared.iter_units())
    blocks = list(iter_blocks(prepared.document, unit, 1))

    assert len(blocks) > 1
    assert all(len(block.text) <= MAX_BLOCK_CHARS for block in blocks)
    assert all(unit.text[block.char_start : block.char_end] == block.text for block in blocks)
    covered_counts = [0] * len(unit.text)
    for block in blocks:
        for index in range(block.char_start, block.char_end):
            covered_counts[index] += 1
    for index, char in enumerate(unit.text):
        if not char.isspace():
            assert covered_counts[index] == 1
    assert prepared.document.parser_version == "utf8-paragraph-v3"


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("bom", [False, True])
def test_text_newline_and_bom_variants_preserve_block_text_and_lines(tmp_path, newline, bom):
    logical_text = "Heading\n\nEnglish and 中文.\nSecond detail.\n\nFinal paragraph."
    encoded = logical_text.replace("\n", newline).encode("utf-8")
    if bom:
        encoded = b"\xef\xbb\xbf" + encoded
    source = tmp_path / f"input-{ord(newline[0])}-{bom}.txt"
    source.write_bytes(encoded)
    prepared = prepare_source(source)
    unit = next(prepared.iter_units())
    blocks = list(iter_blocks(prepared.document, unit, 1))
    assert unit.text == logical_text
    baseline = tmp_path / "baseline.txt"
    baseline.write_bytes(logical_text.encode("utf-8"))
    baseline_prepared = prepare_source(baseline)
    baseline_unit = next(baseline_prepared.iter_units())
    baseline_blocks = list(iter_blocks(baseline_prepared.document, baseline_unit, 1))
    assert [(block.text, block.line_start, block.line_end) for block in blocks] == [
        (block.text, block.line_start, block.line_end) for block in baseline_blocks
    ]


def test_long_single_line_splits_at_sentence_boundaries_and_hard_cuts(tmp_path):
    source_text = "First sentence. " + ("Useful sentence! " * 180) + "尾句。"
    source = tmp_path / "one-line.txt"
    source.write_text(source_text, encoding="utf-8", newline="")
    prepared = prepare_source(source)
    unit = next(prepared.iter_units())
    blocks = list(iter_blocks(prepared.document, unit, 1))

    assert len(blocks) > 1
    assert all(len(block.text) <= MAX_BLOCK_CHARS for block in blocks)
    assert all(source_text[block.char_start : block.char_end] == block.text for block in blocks)
    assert any(block.text.endswith("!") for block in blocks[:-1])
    assert all(block.line_start == block.line_end == 1 for block in blocks)

    chinese = "中文句子。" * 500
    unit = unit.model_copy(update={"text": chinese})
    blocks = list(iter_blocks(prepared.document, unit, 1))
    assert all(len(block.text) <= MAX_BLOCK_CHARS for block in blocks)
    assert all(block.text.endswith("。") for block in blocks[:-1])

    hard = "x" * (MAX_BLOCK_CHARS + 17)
    unit = unit.model_copy(update={"text": hard})
    blocks = list(iter_blocks(prepared.document, unit, 1))
    assert [len(block.text) for block in blocks] == [MAX_BLOCK_CHARS, 17]
    assert "".join(block.text for block in blocks) == hard


def test_empty_text_is_stored_as_visible_no_text_status(tmp_path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text(" \r\n\t\n", encoding="utf-8", newline="")
    prepared = prepare_source(source)
    store = SQLiteDocumentStore(tmp_path / "documents.sqlite3")

    result = store.ingest(prepared.document, prepared.iter_units())

    assert result.document.status == "no_text"
    assert result.empty_unit_indexes == (1,)
    assert store.get_unit(prepared.document.document_id, 1).text == ""
    assert store.get_blocks(prepared.document.document_id) == []


def test_duplicate_source_with_changed_metadata_fails_explicitly(tmp_path) -> None:
    source = tmp_path / "same.txt"
    source.write_text("Same source.", encoding="utf-8")
    first = prepare_source(source, usage_scope="personal")
    changed_metadata = prepare_source(source, usage_scope="public-license")
    store = SQLiteDocumentStore(tmp_path / "documents.sqlite3")

    store.ingest(first.document, first.iter_units())
    with pytest.raises(StoreError, match="different metadata"):
        store.ingest(changed_metadata.document, changed_metadata.iter_units())

    stored = store.get_document(first.document.document_id)
    assert stored is not None and stored.usage_scope == "personal"
    assert store.count_documents() == 1


def test_invalid_utf8_rolls_back_document_insert(tmp_path) -> None:
    source = tmp_path / "invalid.txt"
    source.write_bytes(b"\xff\xfe")
    prepared = prepare_source(source)
    store = SQLiteDocumentStore(tmp_path / "documents.sqlite3")

    with pytest.raises(DocumentIngestError, match="valid UTF-8"):
        store.ingest(prepared.document, prepared.iter_units())

    assert store.count_documents() == 0


def test_store_rolls_back_all_units_when_parser_fails_mid_import(tmp_path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("First paragraph.\n", encoding="utf-8")
    prepared = prepare_source(source)
    store = SQLiteDocumentStore(tmp_path / "documents.sqlite3")

    def broken_units():
        yield ParsedUnit(
            unit_index=1,
            page_number=None,
            text="First paragraph.\n",
            status="ok",
        )
        raise RuntimeError("synthetic parser failure")

    with pytest.raises(RuntimeError, match="synthetic parser failure"):
        store.ingest(prepared.document, broken_units())

    assert store.count_documents() == 0


def test_pdf_ingest_tracks_each_page_and_cli_reads_page_back(tmp_path, capsys) -> None:
    source = tmp_path / "synthetic.pdf"
    _write_two_page_pdf(source)
    database = tmp_path / "documents.sqlite3"

    # These PDF tests exercise pdfplumber; PDFs otherwise default to Docling.
    assert (
        main(
            ["ingest", str(source), "--db", str(database), "--language", "en"]
            + ["--parser", "pdfplumber"]
        )
        == 0
    )
    ingest_output = capsys.readouterr().out
    ingest_report = json.loads(ingest_output)
    document_id = ingest_report["document"]["document_id"]
    store = SQLiteDocumentStore(database)
    document = store.get_document(document_id)
    units = store.get_unit_summaries(document_id)

    assert str(source) not in ingest_output
    assert document is not None
    assert document.page_count == 2
    assert document.unit_count == 2
    assert document.block_count == 1
    assert document.status == "partial"
    assert [(unit.page_number, unit.status) for unit in units] == [
        (1, "ok"),
        (2, "no_text"),
    ]

    assert main(["show", document_id, "--unit", "1", "--db", str(database)]) == 0
    assert "English PDF page one." in capsys.readouterr().out

    assert main(["show", document_id, "--unit", "2", "--db", str(database)]) == 0
    assert "no extractable text" in capsys.readouterr().err


def test_pdf_spacing_default_and_stream_order_have_distinct_source_identity(
    tmp_path, capsys
) -> None:
    source = tmp_path / "two-columns.pdf"
    _write_two_page_pdf(
        source,
        b"BT /F1 12 Tf 72 720 Td (LEFT first.) Tj 0 -18 Td (LEFT NOT 65.) Tj ET\n"
        b"BT /F1 12 Tf 330 720 Td (RIGHT first.) Tj 0 -18 Td (RIGHT 90.) Tj ET\n",
    )
    default = prepare_source(source)
    flowed = prepare_source(source, pdf_reading_order="text-flow")
    geometric_ratio = prepare_source(source, pdf_x_tolerance_ratio=0.15)
    assert default.document.source_sha256 == flowed.document.source_sha256
    assert default.document.document_id != flowed.document.document_id
    assert geometric_ratio.document.document_id == default.document.document_id
    assert "use-text-flow-false;x-tolerance-ratio-0.15" in default.document.parser_version
    assert "use-text-flow-true;x-tolerance-ratio-0.15" in flowed.document.parser_version
    assert default.document.parser_version.endswith(";blocks-v2")
    assert list(default.iter_units())[0].text.splitlines()[0] == "LEFT first. RIGHT first."
    assert list(flowed.iter_units())[0].text == (
        "LEFT first.\nLEFT NOT 65.\nRIGHT first.\nRIGHT 90."
    )
    database = tmp_path / "columns.sqlite3"
    assert (
        main(
            ["ingest", str(source), "--db", str(database), "--pdf-reading-order", "text-flow"]
            + ["--parser", "pdfplumber"]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["document"]["document_id"] == flowed.document.document_id
    store = SQLiteDocumentStore(database)
    unit = store.get_unit(flowed.document.document_id, 1)
    assert unit.text == list(flowed.iter_units())[0].text
    assert store.get_unit(flowed.document.document_id, 2).status == "no_text"
    assert all(
        unit.text[b.char_start : b.char_end] == b.text
        for b in store.get_blocks(flowed.document.document_id)
    )
    ratio_database = tmp_path / "columns-ratio.sqlite3"
    assert (
        main(
            [
                "ingest",
                str(source),
                "--db",
                str(ratio_database),
                "--pdf-x-tolerance-ratio",
                "0.15",
                "--parser",
                "pdfplumber",
            ]
        )
        == 0
    )
    ratio_result = json.loads(capsys.readouterr().out)
    assert ratio_result["document"]["document_id"] == default.document.document_id


def test_pdf_order_rejects_unknown_or_non_pdf_inputs_before_creating_store(tmp_path, capsys):
    source = tmp_path / "plain.txt"
    source.write_text("NOT a PDF.", encoding="utf-8")
    with pytest.raises(DocumentIngestError, match="unsupported PDF reading order"):
        prepare_source(source, pdf_reading_order="automatic")
    with pytest.raises(DocumentIngestError, match="x-tolerance ratio"):
        prepare_source(source, pdf_x_tolerance_ratio=0.15)
    database = tmp_path / "should-not-exist.sqlite3"
    assert (
        main(
            ["ingest", str(source), "--db", str(database), "--pdf-reading-order", "text-flow"]
            + ["--parser", "pdfplumber"]
        )
        == 1
    )
    assert "only to PDF" in capsys.readouterr().err
    assert not database.exists()


@pytest.mark.parametrize("ratio", [0, -0.1, 1.1, float("nan"), float("inf"), True])
def test_pdf_x_tolerance_ratio_rejects_invalid_values(tmp_path, ratio):
    source = tmp_path / "one-page.pdf"
    _write_two_page_pdf(source, b"BT /F1 12 Tf 72 720 Td (Sample text.) Tj ET\n")
    with pytest.raises(DocumentIngestError, match="x-tolerance ratio"):
        prepare_source(source, pdf_x_tolerance_ratio=ratio)


def test_installed_cli_ingests_and_reads_text_from_outside_repository(
    tmp_path,
) -> None:
    source = tmp_path / "bilingual.md"
    source_text = "# Notes\n\nEnglish detail.\n\n中文細節。\n"
    source.write_text(source_text, encoding="utf-8", newline="")
    database = tmp_path / "local" / "documents.sqlite3"
    executable = shutil.which("page-cite-rag")
    assert executable is not None

    ingest = subprocess.run(
        [
            executable,
            "ingest",
            str(source),
            "--db",
            str(database),
            "--usage-scope",
            "synthetic-test",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert ingest.returncode == 0, ingest.stderr
    document_id = json.loads(ingest.stdout)["document"]["document_id"]

    readback = subprocess.run(
        [
            executable,
            "show",
            document_id,
            "--unit",
            "1",
            "--db",
            str(database),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert readback.returncode == 0, readback.stderr
    assert readback.stdout == source_text


def test_corrupt_pdf_is_rejected_before_database_creation(tmp_path) -> None:
    source = tmp_path / "corrupt.pdf"
    source.write_bytes(b"not a PDF")
    database = tmp_path / "documents.sqlite3"

    with pytest.raises(DocumentIngestError, match="cannot open PDF"):
        prepared = prepare_source(source)
        SQLiteDocumentStore(database).ingest(prepared.document, prepared.iter_units())

    assert not database.exists()


def test_unknown_existing_sqlite_database_is_not_modified(tmp_path) -> None:
    database = tmp_path / "existing.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE keep_me (value TEXT NOT NULL)")
        connection.execute("INSERT INTO keep_me VALUES ('preserve')")

    with pytest.raises(StoreError, match="choose a new database file"):
        SQLiteDocumentStore(database)

    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT value FROM keep_me").fetchone() == ("preserve",)


def test_metadata_rejects_parser_mismatch(tmp_path) -> None:
    source = tmp_path / "sample.txt"
    source.write_text("text", encoding="utf-8")
    prepared = prepare_source(source)

    with pytest.raises(ValidationError, match="parser name does not match"):
        DocumentMetadata.model_validate(
            {
                **prepared.document.model_dump(),
                "parser_name": "markdown",
            }
        )


@pytest.mark.parametrize("text", ["# Only title\n", "\n\t ", "A short note."])
def test_nearly_empty_import_warns_without_modifying_source(tmp_path, text, capsys):
    import json

    from page_cite_rag.cli import main
    from page_cite_rag.ingest import prepare_source
    from page_cite_rag.store import SQLiteDocumentStore

    source = tmp_path / "sparse.md"
    source.write_text(text)
    database = tmp_path / "sparse.sqlite3"
    assert main(["ingest", str(source), "--db", str(database)]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert "nearly empty" in report["warnings"][0]
    assert "warning:" in captured.err
    store = SQLiteDocumentStore(database)
    doc = report["document"]["document_id"]
    assert source.read_text() == text
    assert store.get_unit(doc, 1).text == (text if text.strip() else "")
    prepared = prepare_source(source)
    duplicate = store.ingest(prepared.document, prepared.iter_units())
    assert duplicate.duplicate
    assert list(duplicate.warnings) == report["warnings"]
    assert store.get_ingest_warnings(doc) == duplicate.warnings


def test_complete_body_does_not_warn(tmp_path):
    from page_cite_rag.ingest import prepare_source
    from page_cite_rag.store import SQLiteDocumentStore

    source = tmp_path / "complete.md"
    source.write_text("# Heading\n" + "A complete body with substantive content. " * 20)
    prepared = prepare_source(source)
    result = SQLiteDocumentStore(tmp_path / "complete.sqlite3").ingest(
        prepared.document, prepared.iter_units()
    )
    assert result.warnings == ()


def test_docling_log_lines_do_not_enter_the_ingest_json(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from page_cite_rag import docling_document

    text = tmp_path / "paper.md"
    text.write_text("# Paper\n\nOne passage.\n", encoding="utf-8")
    prepared = prepare_source(text, language="en", usage_scope="test")

    def convert_pdf(source, **options):
        print("MatchingPostProcessor WARNING 1 of 116 pdf cells were dropped")
        return SimpleNamespace(
            metadata=prepared.document,
            units=prepared.iter_units,
            block_factory=prepared.block_factory,
            source_manifests=dict,
        )

    monkeypatch.setattr(docling_document, "convert_pdf", convert_pdf)
    source = tmp_path / "paper.pdf"
    assert main(["ingest", str(source), "--db", str(tmp_path / "reading.sqlite3")]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["document"]["status"] == "ready"
    assert "MatchingPostProcessor" in output.err
