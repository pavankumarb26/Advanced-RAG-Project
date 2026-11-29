
 
import io
import logging
from pathlib import Path

from docx import Document
from pypdf import PdfReader


from app.model import embed
from app.vector import upsert
from app.config import settings
from app.db import connection, audit
from app.observability import trace, initialize


initialize()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)

log = logging.getLogger('atlas.worker')


def parse(blob: bytes, suffix: str):
    if suffix == '.pdf':
        reader = PdfReader(io.BytesIO(blob))
        return [
            (i + 1, page.extract_text() or '')
            for i, page in enumerate(reader.pages)
        ]

    if suffix == '.docx':
        doc = Document(io.BytesIO(blob))
        return [
            (1, '\n'.join(p.text for p in doc.paragraphs))
        ]

    if suffix == '.txt':
        return [(1, blob.decode('utf-8'))]

    raise ValueError(f'Unsupported file type: {suffix}')


def chunks(text, size=1200, overlap=180):
    text = ' '.join(text.split())
    pos = 0

    while pos < len(text):
        yield text[pos:pos + size]

        if pos + size >= len(text):
            break

        pos += size - overlap


def resolve_file_path(file_path, upload_dir):
    upload_root = Path(upload_dir).resolve()
    stored_path = Path(file_path)

    if stored_path.is_absolute():
        candidate = stored_path.resolve()
    else:
        project_path = (Path.cwd() / stored_path).resolve()

        if project_path.exists():
            candidate = project_path
        else:
            candidate = (upload_root / stored_path).resolve()

    # Prevent accessing files outside the upload directory.
    try:
        candidate.relative_to(upload_root)
    except ValueError:
        raise ValueError('File path is outside the upload directory')

    return candidate


@trace("process_document")
def process_document(file_path):
    s = settings()

    log.info("Starting ingestion for path: %r", file_path)

    with connection() as conn:
        doc = conn.execute(
            'SELECT * FROM documents WHERE file_path=%s FOR UPDATE',
            (file_path,)
        ).fetchone()

        if not doc:
            log.error("No document found for file_path: %r", file_path)
            return

        log.info(
            "Document found: id=%s status=%s",
            doc["id"],
            doc["status"]
        )

        if doc["status"] == "ready":
            log.info("Document is already ready")
            return

        if doc["status"] not in ("pending", "failed"):
            log.warning("Cannot process document with status: %s", doc["status"])
            return

        conn.execute(
            "UPDATE documents SET status='processing' WHERE id=%s",
            (doc["id"],)
        )

    log.info("Document status changed to processing")

    try:
        resolved_path = resolve_file_path(doc["file_path"], s.upload_dir)
        blob = resolved_path.read_bytes()
        suffix = resolved_path.suffix.lower()
        pages = parse(blob, suffix)

        records = []
        for page_num, text in pages:
            for chunk_idx, chunk_text in enumerate(chunks(text)):
                records.append(
                    {
                        "id": f"{doc['id']}:v{doc['current_version']}:p{page_num}:c{chunk_idx}",
                        "values": embed(chunk_text),
                        "metadata": {
                            "document_id": str(doc["id"]),
                            "tenant_id": doc["tenant_id"],
                            "title": doc["title"],
                            "owner_sub": doc["owner_sub"],
                            "allowed_groups": list(doc["allowed_groups"] or []),
                            "page": page_num,
                            "chunk_index": chunk_idx,
                            "version": doc["current_version"],
                            "text": chunk_text,
                        },
                    }
                )

        if not records:
            raise ValueError("No extractable text found in document")

        batch_size = 100
        for i in range(0, len(records), batch_size):
            upsert(doc["tenant_id"], records[i:i + batch_size])

        with connection() as conn:
            conn.execute(
                "UPDATE documents SET status='ready' WHERE id=%s",
                (doc["id"],),
            )
            audit(
                conn,
                doc["owner_sub"],
                doc["tenant_id"],
                "document_ready",
                {"document_id": str(doc["id"]), "chunks": len(records)},
            )

        log.info("Document %s indexed (%d chunks)", doc["id"], len(records))

    except Exception as exc:
        log.exception("Ingestion failed for document %s", doc["id"])
        with connection() as conn:
            conn.execute(
                "UPDATE documents SET status='failed' WHERE id=%s",
                (doc["id"],),
            )
            audit(
                conn,
                doc["owner_sub"],
                doc["tenant_id"],
                "document_failed",
                {"document_id": str(doc["id"]), "error": str(exc)},
            )
        raise