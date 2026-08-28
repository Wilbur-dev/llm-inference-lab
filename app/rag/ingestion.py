"""PDF / Markdown ingestion with stable document identity and content versions."""

from io import BytesIO
from pathlib import Path

from markdown_it import MarkdownIt
from pypdf import PdfReader

from app.rag.identifiers import build_document_id, build_document_version
from app.rag.models import Document


def _build_document(
    *,
    source: str,
    source_namespace: str,
    source_key: str,
    content: str,
    metadata: dict,
) -> Document:
    normalized_content = content.strip()
    return Document(
        doc_id=build_document_id(source_namespace, source_key),
        source=source,
        content=normalized_content,
        metadata=metadata,
        version=build_document_version(normalized_content),
        source_namespace=source_namespace,
        source_key=source_key,
    )


def _read_pdf_bytes(
    data: bytes,
    source: str,
    *,
    source_namespace: str,
    source_key: str,
) -> Document:
    reader = PdfReader(BytesIO(data))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    content = "\n\n".join(pages).strip()
    return _build_document(
        source=source,
        source_namespace=source_namespace,
        source_key=source_key,
        content=content,
        metadata={"format": "pdf", "page_count": len(reader.pages)},
    )


def _read_markdown_text(
    text: str,
    source: str,
    *,
    source_namespace: str,
    source_key: str,
) -> Document:
    md = MarkdownIt()
    # Keep raw markdown for chunking; render optional for display
    html_preview = md.render(text[:500]) if text else ""
    return _build_document(
        source=source,
        source_namespace=source_namespace,
        source_key=source_key,
        content=text.strip(),
        metadata={"format": "markdown", "html_preview_len": len(html_preview)},
    )


def ingest_file(
    path: Path,
    *,
    source_namespace: str = "local_file",
    source_key: str | None = None,
) -> Document:
    suffix = path.suffix.lower()
    source = str(path.name)
    stable_source_key = source_key or _portable_source_key(path)
    if suffix == ".pdf":
        return _read_pdf_bytes(
            path.read_bytes(),
            source,
            source_namespace=source_namespace,
            source_key=stable_source_key,
        )
    if suffix in {".md", ".markdown"}:
        return _read_markdown_text(
            path.read_text(encoding="utf-8"),
            source,
            source_namespace=source_namespace,
            source_key=stable_source_key,
        )
    raise ValueError(f"Unsupported file type: {suffix}")


def ingest_upload(filename: str, data: bytes) -> Document:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return _read_pdf_bytes(
            data,
            filename,
            source_namespace="upload",
            source_key=filename,
        )
    if lower.endswith(".md") or lower.endswith(".markdown"):
        return _read_markdown_text(
            data.decode("utf-8"),
            filename,
            source_namespace="upload",
            source_key=filename,
        )
    raise ValueError(f"Unsupported upload: {filename}")


def _portable_source_key(path: Path) -> str:
    """Prefer a repository-relative key so IDs survive moving to another machine."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name
