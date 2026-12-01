"""DocMind API: document ingestion + LangGraph-powered grounded chat."""
from __future__ import annotations

import json
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.api.schemas import ChatRequest, TextDocumentRequest
from app.config import get_settings
from app.graph.runner import run_once, stream_events
from app.llm.providers import ProviderNotConfigured
from app.rag.ingest import ingest_file
from app.rag.loaders import SUPPORTED_EXTENSIONS, UnsupportedFileType
from app.rag.registry import DocumentRecord
from app.services import Services

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.services = Services(get_settings())
    yield


app = FastAPI(title="DocMind API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=get_settings().cors_origins, allow_methods=["*"], allow_headers=["*"]
)


def services(request: Request) -> Services:
    return request.app.state.services


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._ -]", "_", Path(name).name)[:120] or "document"


def _index(svc: Services):
    try:
        return svc.require_index()
    except ProviderNotConfigured as e:
        raise HTTPException(503, str(e))


async def _ingest(svc: Services, path: Path, *, doc_id: str, filename: str, source: str, language: Optional[str]) -> DocumentRecord:
    index = _index(svc)
    try:
        result = await run_in_threadpool(
            ingest_file, path, doc_id=doc_id, filename=filename, index=index, settings=svc.settings
        )
    except (UnsupportedFileType, ValueError) as e:
        path.unlink(missing_ok=True)
        raise HTTPException(422, str(e))
    except ProviderNotConfigured as e:
        path.unlink(missing_ok=True)
        raise HTTPException(503, str(e))
    rec = DocumentRecord(
        id=doc_id, filename=filename, source=source, language=language, size_bytes=path.stat().st_size,
        pages=result.pages, chunks=result.chunks, characters=result.characters, created_at=_now(),
    )
    svc.registry.add(rec)
    return rec


# ---- health ------------------------------------------------------------------

@app.get("/api/health")
def health(svc: Services = Depends(services)):
    s = svc.settings
    return {
        "status": "needs_config" if svc.config_error else "ok",
        "config_error": svc.config_error,
        "default_provider": s.llm_provider,
        "chat_providers": s.available_chat_providers(),
        "embedding_provider": s.embedding_provider,
        "documents": len(svc.registry.all()),
        "chunks": svc.index.count() if svc.index else 0,
    }


# ---- documents -----------------------------------------------------------------

@app.get("/api/documents", response_model=list[DocumentRecord])
def list_documents(svc: Services = Depends(services)):
    return svc.registry.all()


@app.post("/api/documents", response_model=DocumentRecord, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    svc: Services = Depends(services),
):
    _index(svc)
    filename = _safe_name(file.filename or "document")
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(422, f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 25 MB)")

    doc_id = uuid.uuid4().hex[:12]
    path = svc.upload_dir / f"{doc_id}{ext}"
    path.write_bytes(data)
    return await _ingest(svc, path, doc_id=doc_id, filename=filename, source="upload", language=language)


@app.post("/api/documents/text", response_model=DocumentRecord, status_code=201)
async def add_text_document(body: TextDocumentRequest, svc: Services = Depends(services)):
    _index(svc)
    doc_id = uuid.uuid4().hex[:12]
    path = svc.upload_dir / f"{doc_id}.txt"
    path.write_text(body.text, encoding="utf-8")
    filename = _safe_name(body.title)
    if not filename.lower().endswith(".txt"):
        filename += ".txt"
    return await _ingest(svc, path, doc_id=doc_id, filename=filename, source="ocr", language=body.language)


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, svc: Services = Depends(services)):
    index = _index(svc)
    rec = svc.registry.remove(doc_id)
    if rec is None:
        raise HTTPException(404, "Document not found")
    index.delete_document(doc_id)
    for p in svc.upload_dir.glob(f"{doc_id}.*"):
        p.unlink(missing_ok=True)


# ---- chat ----------------------------------------------------------------------

def _graph_for(svc: Services, provider: Optional[str]):
    try:
        return svc.graph(provider)
    except ProviderNotConfigured as e:
        raise HTTPException(503, str(e))


@app.post("/api/chat/stream")
async def chat_stream(body: ChatRequest, svc: Services = Depends(services)):
    """Server-Sent Events: route, step, token, citations, done (or error)."""
    graph = _graph_for(svc, body.provider)
    thread_id = body.thread_id or uuid.uuid4().hex
    hint = body.intent_hint.model_dump() if body.intent_hint else None

    async def events():
        try:
            async for event in stream_events(
                graph, question=body.message, thread_id=thread_id, doc_ids=body.doc_ids, intent_hint=hint
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:  # surface model/provider errors to the client
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/chat")
async def chat(body: ChatRequest, svc: Services = Depends(services)):
    graph = _graph_for(svc, body.provider)
    return await run_once(
        graph,
        question=body.message,
        thread_id=body.thread_id or uuid.uuid4().hex,
        doc_ids=body.doc_ids,
        intent_hint=body.intent_hint.model_dump() if body.intent_hint else None,
    )
