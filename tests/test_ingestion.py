from app.rag.ingestion import ingest_file, ingest_upload


def test_ingest_markdown():
    text = b"# Hello\n\nRAG platform week 1."
    doc = ingest_upload("readme.md", text)
    assert doc.metadata["format"] == "markdown"
    assert "RAG" in doc.content


def test_ingest_markdown_has_deterministic_identity_and_content_version():
    data = b"# Stable document\n\nSame content."

    first = ingest_upload("handbook.md", data)
    second = ingest_upload("handbook.md", data)
    changed = ingest_upload("handbook.md", data + b" Updated.")

    assert first.doc_id == second.doc_id == changed.doc_id
    assert first.version == second.version
    assert first.version != changed.version
    assert first.source_namespace == "upload"
    assert first.source_key == "handbook.md"


def test_ingest_file_accepts_explicit_stable_source_identity(tmp_path):
    first_path = tmp_path / "first" / "document.md"
    second_path = tmp_path / "second" / "renamed.md"
    first_path.parent.mkdir()
    second_path.parent.mkdir()
    first_path.write_text("# Stable content", encoding="utf-8")
    second_path.write_text("# Stable content", encoding="utf-8")

    first = ingest_file(
        first_path,
        source_namespace="benchmark_corpus",
        source_key="history/document.md",
    )
    second = ingest_file(
        second_path,
        source_namespace="benchmark_corpus",
        source_key="history/document.md",
    )

    assert first.doc_id == second.doc_id
    assert first.source_namespace == "benchmark_corpus"
    assert first.source_key == "history/document.md"
