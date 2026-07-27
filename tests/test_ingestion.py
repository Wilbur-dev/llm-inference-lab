from app.rag.ingestion import ingest_upload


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
