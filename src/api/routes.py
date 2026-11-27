"""
FastAPI routes for the RAG chatbot API.

This module defines all REST API endpoints for the RAG system.
"""

import asyncio
import io
import json
import shutil
import tempfile
import time
import zipfile
import zlib
from pathlib import Path
from typing import AsyncIterator

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse

from src.api import requestlog
from src.api.security import require_admin, require_service
from src.api.dependencies import (
    IngestionPipelineDep,
    MemoryDep,
    RetrieverDep,
    SettingsDep,
    VectorStoreDep,
    create_retriever_for_method,
    get_chat_chain_for_method,
    get_conversation_memory,
    get_settings,
    get_vectorstore,
)
from src.api.models import (
    ChatRequest,
    ChatResponse,
    CollectionClearResponse,
    DocumentInfo,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    RetrievalMethod,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SessionDeleteResponse,
    SourceDocument,
)
from src.utils.exceptions import (
    ChatGenerationError,
    ChatMemoryError,
    DocumentIngestionError,
    DocumentLoadError,
    DocumentParseError,
    EmptyRetrievalError,
    RetrievalError,
    SessionNotFoundError,
    ValidationError,
)
from src.utils.logging import LoggerMixin, get_correlation_id

# Create API router
router = APIRouter()


class RouteHandlers(LoggerMixin):
    """Handler class for API routes with logging support."""
    
    pass


# Instantiate handler for logging
handler = RouteHandlers()


def _user_dict(request: ChatRequest) -> dict | None:
    return request.user.model_dump(exclude_none=True) if request.user else None


def _claim_session(memory, session_id: str | None, user: dict | None) -> None:
    """Refuse a session that another user started (404: don't confirm it exists)."""
    if session_id and not memory.claim(session_id, user["id"] if user else None):
        handler.logger.warning("session_owner_mismatch", session_id=session_id)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")


def _sse(data: str, event: str | None = None) -> str:
    """Format one SSE event. A newline in data needs its own data: line."""
    head = f"event: {event}\n" if event else ""
    return head + "".join(f"data: {line}\n" for line in data.split("\n")) + "\n"


@router.post(
    "/chat",
    dependencies=[Depends(require_service)],
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Chat with RAG system",
    description="Send a question and get an AI-generated answer based on ingested documents.",
    responses={
        200: {"description": "Successful response with answer and sources"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def chat(
    request: ChatRequest,
    settings: SettingsDep,
    vectorstore: VectorStoreDep,
    memory: MemoryDep,
) -> ChatResponse:
    """
    Chat with the RAG system.
    
    Args:
        request: Chat request with question, optional session_id, and retrieval_method
        settings: Application settings
        vectorstore: Vector store manager
        memory: Conversation memory
        
    Returns:
        ChatResponse with answer, sources, and session_id
        
    Raises:
        HTTPException: If chat processing fails
    """
    correlation_id = get_correlation_id()
    
    handler.logger.info(
        "chat_request_received",
        question_length=len(request.question),
        has_session_id=request.session_id is not None,
        retrieval_method=request.retrieval_method.value,
        correlation_id=correlation_id,
    )
    
    user = _user_dict(request)
    _claim_session(memory, request.session_id, user)
    started = time.perf_counter()
    response = None
    try:
        # Cached per (method, k, mmr) - avoids rebuilding the BM25 index per request
        chat_chain = get_chat_chain_for_method(
            request.retrieval_method, settings, vectorstore
        )
        
        # Process chat request
        response = await chat_chain.chat(
            question=request.question,
            session_id=request.session_id,
            user=user,
        )
        _claim_session(memory, response.session_id, user)
        await requestlog.log(
            request.question,
            response.answer,
            started,
            session_id=response.session_id,
            user=user,
            method=request.retrieval_method.value,
            sources=response.sources,
        )
        
        # Convert to API response format
        api_response = ChatResponse(
            answer=response.answer,
            sources=[
                SourceDocument(
                    filename=source.filename,
                    page=source.page,
                    section=source.section,
                    relevance_score=source.relevance_score,
                    content_preview=source.content_preview,
                    retrieval_method=source.retrieval_method,
                )
                for source in response.sources
            ],
            session_id=response.session_id,
            metadata={
                **(response.metadata or {}),
                "retrieval_method": request.retrieval_method.value,
            },
        )
        
        handler.logger.info(
            "chat_request_completed",
            session_id=response.session_id,
            source_count=len(response.sources),
            retrieval_method=request.retrieval_method.value,
            correlation_id=correlation_id,
        )
        
        return api_response
        
    except SessionNotFoundError as e:
        # Session not found - let the global handler convert this
        raise
    except ChatMemoryError as e:
        # Memory-related error
        raise
    except EmptyRetrievalError as e:
        # No documents found for query
        raise ChatGenerationError(
            message="Unable to generate answer: no relevant documents found",
            details={"question": request.question[:100]},
            cause=e,
        )
    except RetrievalError as e:
        # Retrieval system failed
        raise ChatGenerationError(
            message="Failed to retrieve relevant documents",
            details={"question": request.question[:100]},
            cause=e,
        )
    except ValueError as e:
        # Invalid input data
        raise ValidationError(
            message="Invalid chat request",
            details={"question": request.question[:100]},
            cause=e,
        )
    except Exception as e:
        # Catch-all for unexpected errors
        raise ChatGenerationError(
            message="Chat processing failed",
            details={"question": request.question[:100]},
            cause=e,
        )
    finally:
        if response is None:
            await requestlog.log(
                request.question,
                None,
                started,
                session_id=request.session_id,
                user=user,
                method=request.retrieval_method.value,
                error="chat_failed",
            )


@router.post(
    "/chat/stream",
    dependencies=[Depends(require_service)],
    summary="Stream chat response",
    description="Send a question and receive a streaming response with SSE.",
    responses={
        200: {"description": "Streaming response"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def chat_stream(
    request: ChatRequest,
    settings: SettingsDep,
    vectorstore: VectorStoreDep,
    memory: MemoryDep,
) -> StreamingResponse:
    """
    Stream chat response using Server-Sent Events.
    
    Args:
        request: Chat request with question, optional session_id, and retrieval_method
        settings: Application settings
        vectorstore: Vector store manager
        memory: Conversation memory
        
    Returns:
        StreamingResponse with SSE
        
    Raises:
        HTTPException: If streaming fails
    """
    correlation_id = get_correlation_id()
    
    handler.logger.info(
        "chat_stream_request_received",
        question_length=len(request.question),
        correlation_id=correlation_id,
    )
    
    chat_chain = get_chat_chain_for_method(
        request.retrieval_method, settings, vectorstore
    )
    user = _user_dict(request)
    session_id = request.session_id or memory.create_session()
    _claim_session(memory, session_id, user)
    
    async def generate() -> AsyncIterator[str]:
        """Generate SSE events from chat stream."""
        # Sent first, so a client can follow up even if the stream dies
        yield _sse(json.dumps({"session_id": session_id}), event="session")
        sources: list = []
        parts: list[str] = []
        error = None
        started = time.perf_counter()
        try:
            async for chunk in chat_chain.stream_chat(
                question=request.question,
                session_id=session_id,
                sources=sources,
                user=user,
            ):
                parts.append(chunk)
                yield _sse(chunk)
            
            yield _sse(json.dumps([s.to_dict() for s in sources]), event="sources")
            
        except ChatGenerationError as e:
            error = "chat_failed"
            yield _sse(json.dumps({"error": e.message}))
        except Exception as e:
            error = "stream_failed"
            handler.logger.error(
                "chat_stream_failed",
                error=str(e),
                correlation_id=correlation_id,
                exc_info=True,
            )
            yield _sse(json.dumps({"error": "Streaming failed"}))
        finally:
            # Also runs when the client disconnects mid-stream (partial answer).
            await requestlog.log(
                request.question,
                "".join(parts).strip() or None,
                started,
                session_id=session_id,
                user=user,
                method=request.retrieval_method.value,
                sources=sources,
                error=error,
            )
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@router.post(
    "/search",
    dependencies=[Depends(require_service)],
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Search documents",
    description="Search for relevant documents using the specified retrieval method.",
    responses={
        200: {"description": "Search results"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def search(
    request: SearchRequest,
    settings: SettingsDep,
    vectorstore: VectorStoreDep,
) -> SearchResponse:
    """
    Search documents for relevant content.
    
    Args:
        request: Search request with query, parameters, and retrieval_method
        settings: Application settings
        vectorstore: Vector store manager
        
    Returns:
        SearchResponse with matching documents
        
    Raises:
        HTTPException: If search fails
    """
    correlation_id = get_correlation_id()
    
    handler.logger.info(
        "search_request_received",
        query_length=len(request.query),
        limit=request.limit,
        use_mmr=request.use_mmr,
        retrieval_method=request.retrieval_method.value,
        correlation_id=correlation_id,
    )
    
    try:
        # Create retriever based on requested method with the requested limit
        retriever = create_retriever_for_method(
            method=request.retrieval_method,
            settings=settings,
            vectorstore=vectorstore,
            k=request.limit,
        )
        
        # Perform search using the async retrieve method
        documents = await retriever.retrieve(request.query)
        
        # Convert to API response format
        results = [
            SearchResult(
                content=doc.content,
                metadata=doc.metadata,
                score=doc.score,
                source=doc.source,
            )
            for doc in documents
        ]
        
        handler.logger.info(
            "search_request_completed",
            result_count=len(results),
            retrieval_method=request.retrieval_method.value,
            correlation_id=correlation_id,
        )
        
        return SearchResponse(
            results=results,
            count=len(results),
            query=request.query,
        )
        
    except EmptyRetrievalError as e:
        # No results found - return empty results (not an error)
        handler.logger.info(
            "search_no_results",
            query=request.query[:100],
            correlation_id=correlation_id,
        )
        return SearchResponse(
            results=[],
            count=0,
            query=request.query,
        )
    except RetrievalError as e:
        # Retrieval system failed
        raise
    except ValueError as e:
        # Invalid search parameters
        raise ValidationError(
            message="Invalid search request",
            details={"query": request.query[:100], "limit": request.limit},
            cause=e,
        )
    except Exception as e:
        # Catch-all for unexpected errors
        raise RetrievalError(
            message="Search failed",
            details={"query": request.query[:100]},
            cause=e,
        )


@router.post(
    "/ingest",
    dependencies=[Depends(require_admin)],
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest document",
    description="Upload and ingest a document file into the knowledge base.",
    responses={
        201: {"description": "Document ingested successfully"},
        400: {"model": ErrorResponse, "description": "Invalid file or request"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def ingest_document(
    settings: SettingsDep,
    file: UploadFile = File(..., description="Document file to ingest"),
    pipeline: IngestionPipelineDep = None,
) -> IngestResponse:
    """
    Ingest a document file.
    
    Args:
        settings: Application settings
        file: Uploaded document file
        pipeline: Ingestion pipeline dependency
        
    Returns:
        IngestResponse with ingestion results
        
    Raises:
        HTTPException: If ingestion fails
    """
    correlation_id = get_correlation_id()
    
    handler.logger.info(
        "ingest_request_received",
        filename=file.filename,
        content_type=file.content_type,
        correlation_id=correlation_id,
    )
    
    # Validate file type
    allowed_extensions = {".pdf", ".txt", ".md"}
    file_ext = Path(file.filename).suffix.lower() if file.filename else ""
    
    if file_ext not in allowed_extensions:
        handler.logger.warning(
            "ingest_request_invalid_file_type",
            filename=file.filename,
            extension=file_ext,
            correlation_id=correlation_id,
        )
        raise ValidationError(
            message=f"Unsupported file type: {file_ext}",
            details={
                "filename": file.filename,
                "extension": file_ext,
                "allowed_extensions": list(allowed_extensions),
            },
        )
    
    max_bytes = settings.chunking.max_file_size_mb * 1024 * 1024
    content = await _read_capped(file, max_bytes)
    if content is None:
        raise ValidationError(
            message=f"File too large: {file.filename}",
            details={"max_file_size_mb": settings.chunking.max_file_size_mb},
        )
    
    # Save uploaded file to temporary location
    temp_path = None
    try:
        # Keep the real filename: it's what re-ingest replaces by, and what sources show
        temp_path = str(Path(tempfile.mkdtemp()) / Path(file.filename).name)
        await asyncio.to_thread(Path(temp_path).write_bytes, content)
        
        handler.logger.debug(
            "file_saved_temporarily",
            temp_path=temp_path,
            size_bytes=len(content),
            correlation_id=correlation_id,
        )
        
        # Ingest document
        result = await pipeline.ingest_file(temp_path)
        
        # Convert to API response format
        response = IngestResponse(
            success=result.success,
            filename=file.filename or "unknown",
            file_path=file.filename,
            chunks_created=result.num_chunks_created,
            chunks_stored=result.num_chunks_stored,
            documents_loaded=result.num_documents_loaded,
            file_type=file_ext.lstrip("."),
            error_message=result.error,
        )
        
        handler.logger.info(
            "ingest_request_completed",
            filename=file.filename,
            success=result.success,
            chunks_created=result.num_chunks_created,
            correlation_id=correlation_id,
        )
        
        # New chunks landed: drop cached retrievers so BM25 reindexes
        from src.api.dependencies import invalidate_retriever_caches
        invalidate_retriever_caches()
        
        return response
        
    except FileNotFoundError as e:
        # File doesn't exist
        raise DocumentLoadError(
            message=f"Document file not found: {file.filename}",
            details={"filename": file.filename, "path": temp_path},
            cause=e,
        )
    except PermissionError as e:
        # Permission denied reading file
        raise DocumentLoadError(
            message=f"Permission denied reading document: {file.filename}",
            details={"filename": file.filename, "path": temp_path},
            cause=e,
        )
    except DocumentLoadError as e:
        # Document loading failed
        raise
    except DocumentParseError as e:
        # Document parsing failed
        raise
    except Exception as e:
        # Catch-all for unexpected errors
        raise DocumentIngestionError(
            message=f"Failed to ingest document: {file.filename}",
            details={"filename": file.filename},
            cause=e,
        )
    finally:
        # Always clean up temp file
        if temp_path is not None:
            shutil.rmtree(Path(temp_path).parent, ignore_errors=True)


@router.post(
    "/ingest/text",
    dependencies=[Depends(require_admin)],
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest raw text",
    description=(
        "Ingest text sent as JSON instead of a file. Re-sending the same `name` "
        "replaces the previous version."
    ),
)
async def ingest_text(
    request: IngestTextRequest,
    pipeline: IngestionPipelineDep = None,
) -> IngestResponse:
    # Same path as a file upload (frontmatter, replace-by-name, batched embeds)
    name = Path(request.name).name
    if Path(name).suffix.lower() not in {".md", ".txt"}:
        name += ".txt"
    workdir = Path(tempfile.mkdtemp())
    try:
        path = workdir / name
        path.write_text(request.text, encoding="utf-8")
        result = await pipeline.ingest_file(path)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        from src.api.dependencies import invalidate_retriever_caches
        invalidate_retriever_caches()
    return IngestResponse(
        success=result.success,
        filename=name,
        file_path=None,
        chunks_created=result.num_chunks_created,
        chunks_stored=result.num_chunks_stored,
        documents_loaded=result.num_documents_loaded,
        file_type=Path(name).suffix.lstrip("."),
        error_message=result.error,
    )


_INGEST_EXTENSIONS = {".pdf", ".txt", ".md"}
_ZIP_MAX_MEMBERS = 500
_ZIP_SIZE_FACTOR = 4  # a zip, and all it extracts to, may weigh this many max-size files


async def _read_capped(upload: UploadFile, max_bytes: int) -> bytes | None:
    """Read an upload, or return None when it is over max_bytes."""
    data = await upload.read(max_bytes + 1)
    return None if len(data) > max_bytes else data


@router.post(
    "/ingest/batch",
    dependencies=[Depends(require_admin)],
    response_model=list[IngestResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Ingest many documents",
    description=(
        "Upload several files and/or .zip archives in one request. A file whose "
        "name was ingested before replaces its old chunks."
    ),
)
async def ingest_batch(
    settings: SettingsDep,
    files: list[UploadFile] = File(..., description="Documents (.pdf/.txt/.md) or .zip archives"),
    pipeline: IngestionPipelineDep = None,
) -> list[IngestResponse]:
    max_bytes = settings.chunking.max_file_size_mb * 1024 * 1024
    max_zip_bytes = max_bytes * _ZIP_SIZE_FACTOR
    workdir = Path(tempfile.mkdtemp())
    results: list[IngestResponse] = []
    try:
        paths: list[Path] = []
        for upload in files:
            name = Path(upload.filename or "").name
            ext = Path(name).suffix.lower()
            data = await _read_capped(upload, max_zip_bytes if ext == ".zip" else max_bytes)
            if data is None:
                results.append(_skipped(name, "file too large"))
            elif ext == ".zip":
                try:
                    archive = zipfile.ZipFile(io.BytesIO(data))
                except zipfile.BadZipFile:
                    results.append(_skipped(name, "not a valid zip file"))
                    continue
                extracted = 0
                for count, member in enumerate(archive.infolist()):
                    if count >= _ZIP_MAX_MEMBERS:
                        results.append(_skipped(name, f"only the first {_ZIP_MAX_MEMBERS} entries were read"))
                        break
                    # basename only (no path traversal); skip macOS "__MACOSX/._x" junk
                    member_name = Path(member.filename).name
                    if member.is_dir() or "__MACOSX" in member.filename or member_name.startswith("."):
                        continue
                    if Path(member_name).suffix.lower() not in _INGEST_EXTENSIONS:
                        results.append(_skipped(member_name, "unsupported file type"))
                    elif member.file_size > max_bytes:
                        results.append(_skipped(member_name, "file too large"))
                    elif extracted + member.file_size > max_zip_bytes:
                        results.append(_skipped(member_name, "archive too large when extracted"))
                    else:
                        extracted += member.file_size
                        dest = workdir / member_name
                        try:
                            await asyncio.to_thread(lambda: dest.write_bytes(archive.read(member)))
                        except (zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError):
                            results.append(_skipped(member_name, "corrupt or encrypted zip entry"))
                            continue
                        paths.append(dest)
            elif ext in _INGEST_EXTENSIONS:
                (workdir / name).write_bytes(data)
                paths.append(workdir / name)
            else:
                results.append(_skipped(name, "unsupported file type"))

        for path in dict.fromkeys(paths):  # same name twice in one batch: ingest once
            result = await pipeline.ingest_file(path)
            results.append(IngestResponse(
                success=result.success,
                filename=path.name,
                file_path=path.name,
                chunks_created=result.num_chunks_created,
                chunks_stored=result.num_chunks_stored,
                documents_loaded=result.num_documents_loaded,
                file_type=path.suffix.lstrip("."),
                error_message=result.error,
            ))

        handler.logger.info(
            "ingest_batch_completed",
            files=len(results),
            failed=sum(not r.success for r in results),
            correlation_id=get_correlation_id(),
        )
        return results
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        from src.api.dependencies import invalidate_retriever_caches
        invalidate_retriever_caches()


def _skipped(filename: str, reason: str) -> IngestResponse:
    return IngestResponse(
        success=False, filename=filename, chunks_created=0, chunks_stored=0,
        documents_loaded=0, file_type=Path(filename).suffix.lstrip("."), error_message=reason,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health check",
    description="Check the health status of the RAG system and its components.",
    responses={
        200: {"description": "System health status"},
    },
)
async def health_check(
    vectorstore: VectorStoreDep,
    settings: SettingsDep,
) -> HealthResponse:
    """
    Health check endpoint.
    
    Args:
        vectorstore: Vector store dependency
        settings: Settings dependency
        
    Returns:
        HealthResponse with system status
    """
    correlation_id = get_correlation_id()
    
    handler.logger.debug(
        "health_check_requested",
        correlation_id=correlation_id,
    )
    
    # Check vectorstore health
    try:
        vectorstore_healthy = await vectorstore.health_check()
    except Exception:
        vectorstore_healthy = False
    
    # Determine overall status
    services = {
        "vectorstore": vectorstore_healthy,
        "llm": True,  # Assume LLM is available (could add actual check)
        "embeddings": True,  # Assume embeddings are available
    }
    
    all_healthy = all(services.values())
    status_str = "healthy" if all_healthy else "degraded"
    
    return HealthResponse(
        status=status_str,
        services=services,
        version="1.0.0",
    )


@router.get(
    "/documents",
    dependencies=[Depends(require_admin)],
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List ingested documents",
    description="List all documents that have been ingested into the knowledge base with metadata.",
    responses={
        200: {"description": "List of ingested documents"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def list_documents(
    vectorstore: VectorStoreDep,
) -> DocumentListResponse:
    """
    List all ingested documents.
    
    Returns a list of unique documents grouped by source file,
    including metadata like chunk count, file type, and content preview.
    
    Args:
        vectorstore: Vector store dependency
        
    Returns:
        DocumentListResponse with list of documents
        
    Raises:
        HTTPException: If listing fails
    """
    correlation_id = get_correlation_id()
    
    handler.logger.info(
        "list_documents_requested",
        correlation_id=correlation_id,
    )
    
    try:
        # Get documents from vectorstore
        doc_list = await asyncio.to_thread(vectorstore.list_documents)
        
        # Convert to response format
        documents = [
            DocumentInfo(
                source=doc["source"],
                file_name=doc["file_name"],
                file_type=doc["file_type"],
                chunk_count=doc["chunk_count"],
                sample_content=doc.get("sample_content"),
                pages=doc.get("pages"),
                page_count=doc.get("page_count"),
            )
            for doc in doc_list
        ]
        
        # Calculate total chunks
        total_chunks = sum(doc.chunk_count for doc in documents)
        
        handler.logger.info(
            "list_documents_completed",
            document_count=len(documents),
            total_chunks=total_chunks,
            correlation_id=correlation_id,
        )
        
        return DocumentListResponse(
            documents=documents,
            count=len(documents),
            total_chunks=total_chunks,
        )
        
    except Exception as e:
        handler.logger.error(
            "list_documents_failed",
            error=str(e),
            correlation_id=correlation_id,
            exc_info=True,
        )
        raise RetrievalError(
            message="Failed to list documents",
            details={},
            cause=e,
        )


@router.delete(
    "/session/{session_id}",
    dependencies=[Depends(require_service)],
    response_model=SessionDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Clear session",
    description="Clear a conversation session and its history.",
    responses={
        200: {"description": "Session cleared successfully"},
        404: {"model": ErrorResponse, "description": "Session not found"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def clear_session(
    session_id: str,
    memory: MemoryDep,
) -> SessionDeleteResponse:
    """
    Clear a conversation session.
    
    Args:
        session_id: Session ID to clear
        memory: Conversation memory dependency
        
    Returns:
        SessionDeleteResponse confirming deletion
        
    Raises:
        HTTPException: If session not found or deletion fails
    """
    correlation_id = get_correlation_id()
    
    handler.logger.info(
        "session_delete_requested",
        session_id=session_id,
        correlation_id=correlation_id,
    )
    
    try:
        # Check if session exists
        if session_id not in memory.list_sessions():
            handler.logger.warning(
                "session_not_found",
                session_id=session_id,
                correlation_id=correlation_id,
            )
            raise SessionNotFoundError(
                message=f"Session not found: {session_id}",
                details={"session_id": session_id},
            )
        
        # Clear session
        memory.clear_session(session_id)
        
        handler.logger.info(
            "session_deleted",
            session_id=session_id,
            correlation_id=correlation_id,
        )
        
        return SessionDeleteResponse(
            message="Session cleared successfully",
            session_id=session_id,
        )
        
    except SessionNotFoundError:
        # Re-raise to let global handler convert
        raise
    except ChatMemoryError as e:
        # Memory operation failed
        raise
    except Exception as e:
        # Catch-all for unexpected errors
        raise ChatMemoryError(
            message=f"Failed to clear session: {session_id}",
            details={"session_id": session_id},
            cause=e,
        )


@router.delete(
    "/collection",
    dependencies=[Depends(require_admin)],
    response_model=CollectionClearResponse,
    status_code=status.HTTP_200_OK,
    summary="Clear collection",
    description="Delete all documents from the vector store collection.",
    responses={
        200: {"description": "Collection cleared successfully"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def clear_collection(
    vectorstore: VectorStoreDep,
) -> CollectionClearResponse:
    """
    Clear all documents from the vector store collection.
    
    Warning: This operation is irreversible!
    
    Args:
        vectorstore: Vector store dependency
        
    Returns:
        CollectionClearResponse with deletion count
        
    Raises:
        HTTPException: If deletion fails
    """
    correlation_id = get_correlation_id()
    
    handler.logger.info(
        "collection_clear_requested",
        correlation_id=correlation_id,
    )
    
    try:
        # Get current count
        count = await asyncio.to_thread(vectorstore.get_collection_count)
        
        # Delete collection
        await vectorstore.delete_collection()
        
        from src.api.dependencies import invalidate_retriever_caches
        invalidate_retriever_caches()
        
        handler.logger.info(
            "collection_cleared",
            documents_deleted=count,
            correlation_id=correlation_id,
        )
        
        return CollectionClearResponse(
            message="Collection cleared successfully",
            documents_deleted=count,
        )
        
    except Exception as e:
        handler.logger.error(
            "collection_clear_failed",
            error=str(e),
            correlation_id=correlation_id,
            exc_info=True,
        )
        raise DocumentIngestionError(
            message="Failed to clear collection",
            details={},
            cause=e,
        )


__all__ = ["router"]
