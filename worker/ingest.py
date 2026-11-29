
 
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

    with connection() as conn:
        doc = conn.execute(
            'SELECT * FROM documents WHERE file_path=%s FOR UPDATE',
            (file_path,)
        ).fetchone()

        if not doc or doc['status'] == 'ready':
            return

        if doc['status'] not in ('pending', 'failed'):
            return

        conn.execute(
            "UPDATE documents SET status='processing' WHERE id=%s",
            (doc['id'],)
        )

    try:
        path = resolve_file_path(doc['file_path'], s.upload_dir)

        if not path.is_file():
            raise FileNotFoundError(f'Document not found: {path.name}')

        if path.stat().st_size > s.max_upload_bytes:
            raise ValueError('Upload too large')

        blob = path.read_bytes()

        if len(blob) > s.max_upload_bytes:
            raise ValueError('Upload too large')

        suffix = path.suffix.lower()

        if suffix == '.pdf' and not blob.startswith(b'%PDF'):
            raise ValueError('Invalid PDF')

        pages = parse(blob, suffix)

        parts = [
            (page, part)
            for page, text in pages
            for part in chunks(text)
        ]

        if not parts:
            raise ValueError(
                'No extractable text; scanned PDFs need OCR'
            )

        vectors = []

        for i, (page, part) in enumerate(parts):
            vectors.append({
                'id': f'{doc["id"]}:{doc["current_version"]}:{i}',
                'values': embed(part),
                'metadata': {
                    'document_id': str(doc['id']),
                    'title': doc['title'],
                    'page': page,
                    'text': part,
                    'owner_sub': doc['owner_sub'],
                    'allowed_groups': doc['allowed_groups']
                }
            })

        # Store vectors in small batches.
        for i in range(0, len(vectors), 50):
            upsert(
                doc['tenant_id'],
                vectors[i:i + 50]
            )

        with connection() as conn:
            conn.execute(
                "UPDATE documents SET status='ready' WHERE id=%s",
                (doc['id'],)
            )

            audit(
                conn,
                doc['owner_sub'],
                doc['tenant_id'],
                'ingest_ready',
                {
                    'document_id': str(doc['id']),
                    'chunks': len(parts)
                }
            )

        log.info(
            'Ingested document %s chunks=%d',
            doc['id'],
            len(parts)
        )

    except Exception:
        log.exception(
            'Ingestion failed for document %s',
            doc['id']
        )

        with connection() as conn:
            conn.execute(
                "UPDATE documents SET status='failed' WHERE id=%s",
                (doc['id'],)
            )

        raise
