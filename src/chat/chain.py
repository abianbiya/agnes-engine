"""
RAG chain implementation for conversational question-answering.

This module implements the complete RAG (Retrieval-Augmented Generation) chain
using LangChain Expression Language (LCEL) with support for conversation history,
source citations, and streaming responses.
"""

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from src.chat.memory import ConversationMemory
from src.chat.prompts import (
    CONDENSE_QUESTION_PROMPT,
    RAG_CHAT_PROMPT,
    format_chat_history,
    format_docs_for_context,
    format_user_context,
    strip_source_mentions,
)
from src.retrieval.faq import FAQMatch, FAQMatcher
from src.retrieval.retriever import RAGRetriever, RetrievedDocument
from src.utils.logging import LoggerMixin

# Number of trailing messages kept in the prompt. window_size is 10 pairs;
# feeding all 20 messages every turn is pure prefill cost for no accuracy gain.
HISTORY_TURNS = 6

# A question only needs the extra condensing LLM call when it leans on the
# previous turn. Everything else goes straight to retrieval and saves a full
# round trip (~1-3s on gemma3:12b).
_ANAPHORA = re.compile(
    r"\b(itu|tersebut|tadi|ini|sebelumnya|mereka|dia|beliau|terus|lalu|kemudian|"
    r"keduanya|tersebut\?|it|that|those|these|they|them|he|she|previous|above)\b",
    re.IGNORECASE,
)


def _needs_condense(question: str) -> bool:
    """True when the question is too short or references the conversation."""
    return len(question.split()) < 6 or bool(_ANAPHORA.search(question))


def _scrub_stream_line(line: str) -> Optional[str]:
    """Scrub one streamed line. Returns None when it was nothing but a citation."""
    if not line.strip():
        return ""  # paragraph break
    cleaned = strip_source_mentions(line)
    if not cleaned:
        return None
    return line[: len(line) - len(line.lstrip())] + cleaned  # keep list indentation


@dataclass
class SourceDocument:
    """
    Represents a source document cited in the response.
    
    Attributes:
        filename: Name of the source file
        page: Page number (if applicable)
        section: Section name (if applicable)
        relevance_score: Retrieval relevance score
        content_preview: Preview of the referenced content
        retrieval_method: Method used to retrieve this document
            ("semantic", "bm25", or "hybrid" if found by both)
    """
    filename: str
    page: Optional[int] = None
    section: Optional[str] = None
    relevance_score: float = 0.0
    content_preview: Optional[str] = None
    retrieval_method: str = "semantic"
    
    @classmethod
    def from_retrieved_doc(cls, doc: RetrievedDocument) -> "SourceDocument":
        """
        Create SourceDocument from RetrievedDocument.
        
        Args:
            doc: Retrieved document from RAGRetriever
            
        Returns:
            SourceDocument instance
        """
        # Extract metadata
        source = doc.metadata.get("source", "unknown")
        # file_name, because chunks ingested through the API once stored a temp path as source
        filename = doc.metadata.get("file_name") or Path(source).name
        page = doc.metadata.get("page")
        section = doc.metadata.get("section")
        
        # Create preview (first 100 chars)
        preview = doc.content[:100] + "..." if len(doc.content) > 100 else doc.content
        
        return cls(
            filename=filename,
            page=page,
            section=section,
            relevance_score=doc.score,
            content_preview=preview,
            retrieval_method=getattr(doc, "retrieval_method", "semantic"),
        )
    
    @classmethod
    def from_faq(cls, match: FAQMatch) -> "SourceDocument":
        answer = match.entry.answer
        return cls(
            filename=match.entry.source,
            section=match.entry.question,
            relevance_score=match.score,
            content_preview=answer[:100] + "..." if len(answer) > 100 else answer,
            retrieval_method="faq",
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "filename": self.filename,
            "page": self.page,
            "section": self.section,
            "relevance_score": round(self.relevance_score, 4),
            "content_preview": self.content_preview,
            "retrieval_method": self.retrieval_method,
        }


@dataclass
class ChatResponse:
    """
    Response from the RAG chat chain.
    
    Attributes:
        answer: Generated answer text
        sources: List of source documents cited
        session_id: Session identifier
        metadata: Additional metadata (e.g., token usage, timing)
    """
    answer: str
    sources: List[SourceDocument]
    session_id: str
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "answer": self.answer,
            "sources": [src.to_dict() for src in self.sources],
            "session_id": self.session_id,
            "metadata": self.metadata or {},
        }


class RAGChatChain(LoggerMixin):
    """
    Conversational RAG chain with memory and source citation.
    
    Implements the complete RAG workflow:
    1. Condense follow-up questions using chat history
    2. Retrieve relevant documents
    3. Generate answer with source citations
    4. Track conversation history
    
    Attributes:
        llm: Language model for generation
        retriever: Document retriever
        memory: Conversation memory manager
        chain: Compiled LangChain LCEL chain
    """
    
    def __init__(
        self,
        llm: BaseChatModel,
        retriever: RAGRetriever,
        memory: ConversationMemory,
        use_mmr: bool = False,
        faq: Optional[FAQMatcher] = None,
    ):
        """
        Initialize RAG chat chain.
        
        Args:
            llm: LangChain chat model
            retriever: RAG retriever for document search
            memory: Conversation memory manager
            use_mmr: Whether to use MMR for diverse results (default: False)
            faq: FAQ fast path; a confident match is answered verbatim, skipping RAG
        """
        super().__init__()
        
        self.llm = llm
        self.retriever = retriever
        self.memory = memory
        self.use_mmr = use_mmr
        self.faq = faq
        self.chain = self._build_chain()
        
        self.logger.info(
            "initialized_rag_chat_chain",
            llm_model=getattr(llm, "model_name", "unknown"),
            use_mmr=use_mmr,
        )
    
    def _build_chain(self) -> Runnable:
        """
        Build the RAG chain using LangChain Expression Language (LCEL).
        
        Chain flow:
        1. Check if chat history exists
        2. If yes, condense the question to standalone form
        3. Retrieve relevant documents
        4. Format context from documents
        5. Generate answer with LLM
        6. Parse output
        
        Returns:
            Compiled LangChain runnable
        """
        # Chain to condense follow-up questions
        condense_chain = (
            {
                "chat_history": lambda x: format_chat_history(
                    x["chat_history"][-HISTORY_TURNS:]
                ),
                "question": lambda x: x["question"],
            }
            | CONDENSE_QUESTION_PROMPT
            | self.llm
            | StrOutputParser()
        )
        
        # Function to handle conditional condensing
        async def get_standalone_question(inputs: Dict[str, Any]) -> str:
            """Get standalone question (condensed if history exists)."""
            chat_history = inputs.get("chat_history", [])
            question = inputs["question"]
            
            # Skip the round trip when there is nothing to resolve against, or
            # when the question already stands on its own.
            if not chat_history or not _needs_condense(question):
                return question
            
            # Otherwise, condense the question
            return await condense_chain.ainvoke(inputs)
        
        # Main RAG chain
        # Use RunnableLambda with afunc for async retrieval
        async def retrieve_context(x: Dict[str, Any]) -> str:
            return await self._retrieve_and_format(x["standalone_question"], x["retrieved_docs"])
        
        rag_chain = (
            RunnablePassthrough.assign(
                standalone_question=RunnableLambda(
                    func=lambda x: x["question"], afunc=get_standalone_question
                )
            )
            | RunnableParallel({
                "context": RunnableLambda(func=lambda x: "", afunc=retrieve_context),
                "chat_history": lambda x: format_chat_history(
                    x.get("chat_history", [])[-HISTORY_TURNS:]
                ),
                "question": lambda x: x["standalone_question"],
                "user_context": lambda x: x.get("user_context", ""),
            })
            | RAG_CHAT_PROMPT
            | self.llm
            | StrOutputParser()
        )
        
        return rag_chain
    
    async def _faq_hit(
        self, question: str, chat_history: List[BaseMessage]
    ) -> Optional[FAQMatch]:
        """A confident FAQ match, or None to use RAG. Never raises."""
        # A follow-up ("kalau yang S2?") only makes sense with the history,
        # which the condensing step in the RAG lane resolves.
        if self.faq is None or (chat_history and _needs_condense(question)):
            return None
        try:
            hit = await asyncio.to_thread(self.faq.match, question)
        except Exception as e:
            self.logger.warning("faq_match_failed", error=str(e))
            return None
        if hit:
            self.logger.info("faq_hit", score=round(hit.score, 4), question=hit.entry.question[:80])
        return hit
    
    async def _retrieve_and_format(
        self, query: str, retrieved_docs: List[RetrievedDocument]
    ) -> str:
        """
        Retrieve documents and format them for context.
        
        Uses simple keyword-based query expansion for Indonesian queries
        to improve semantic search reliability.
        
        Args:
            query: Search query
            retrieved_docs: Per-call list that receives the documents. The chain
                is shared between requests, so they cannot live on self.
            
        Returns:
            Formatted context string
        """
        # Use original query directly - expansion was hurting retrieval quality
        # due to diluting semantic similarity
        search_query = query
        
        self.logger.debug("query_search", search_query=search_query[:200])
        
        # Retrieve documents using the query
        docs = await self.retriever.retrieve(search_query)
        
        # Convert to LangChain Document format for formatting
        from langchain_core.documents import Document
        lc_docs = [
            Document(page_content=doc.content, metadata=doc.metadata)
            for doc in docs
        ]
        
        retrieved_docs.extend(docs)
        
        formatted_context = format_docs_for_context(lc_docs)
        
        self.logger.debug(
            "formatted_context", context_length=len(formatted_context)
        )
        
        return formatted_context
    
    async def chat(
        self,
        question: str,
        session_id: Optional[str] = None,
        user: Optional[Dict[str, Any]] = None,
    ) -> ChatResponse:
        """
        Process a chat question and return a response with sources.
        
        Args:
            question: User's question
            session_id: Session identifier for conversation history.
                If None, a new session will be created.
            
        Returns:
            ChatResponse with answer and source citations
        """
        # Create session if not provided
        if session_id is None:
            session_id = self.memory.create_session()
        
        self.logger.info(
            "processing_chat_request",
            session_id=session_id,
            question_length=len(question),
        )
        
        # Get conversation history
        chat_history = self.memory.get_messages(session_id)
        
        hit = await self._faq_hit(question, chat_history)
        if hit:
            self.memory.add_exchange(session_id, question, hit.entry.answer)
            return ChatResponse(
                answer=hit.entry.answer,
                sources=[SourceDocument.from_faq(hit)],
                session_id=session_id,
                metadata={"lane": "faq", "faq_score": round(hit.score, 4)},
            )
        
        # Prepare input
        retrieved_docs: List[RetrievedDocument] = []
        chain_input = {
            "question": question,
            "chat_history": chat_history,
            "retrieved_docs": retrieved_docs,
            "user_context": format_user_context(user),
        }
        
        # Invoke chain
        try:
            answer = strip_source_mentions(await self.chain.ainvoke(chain_input))
            
            # Extract sources from retrieved documents
            sources = [
                SourceDocument.from_retrieved_doc(doc) for doc in retrieved_docs
            ]
            
            # Add exchange to memory
            self.memory.add_exchange(session_id, question, answer)
            
            response = ChatResponse(
                answer=answer,
                sources=sources,
                session_id=session_id,
            )
            
            self.logger.info(
                "chat_response_generated",
                session_id=session_id,
                answer_length=len(answer),
                source_count=len(sources),
            )
            
            return response
            
        except Exception as e:
            self.logger.error(
                "chat_processing_failed",
                session_id=session_id,
                error=str(e),
                exc_info=True,
            )
            raise
    
    async def stream_chat(
        self,
        question: str,
        session_id: Optional[str] = None,
        sources: Optional[List[SourceDocument]] = None,
        user: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[str]:
        """
        Stream chat response tokens in real-time.
        
        Args:
            question: User's question
            session_id: Session identifier. If None, a new session will be created.
            sources: Optional list that receives the source documents once the
                stream has finished.
            
        Yields:
            Response text chunks as they are generated
        """
        # Create session if not provided
        if session_id is None:
            session_id = self.memory.create_session()
        
        self.logger.info(
            "processing_streaming_chat",
            session_id=session_id,
            question_length=len(question),
        )
        
        # Get conversation history
        chat_history = self.memory.get_messages(session_id)
        
        hit = await self._faq_hit(question, chat_history)
        if hit:
            if sources is not None:
                sources.append(SourceDocument.from_faq(hit))
            self.memory.add_exchange(session_id, question, hit.entry.answer)
            yield hit.entry.answer
            return
        
        # Prepare input
        retrieved_docs: List[RetrievedDocument] = []
        chain_input = {
            "question": question,
            "chat_history": chat_history,
            "retrieved_docs": retrieved_docs,
            "user_context": format_user_context(user),
        }
        
        # Stream response.
        # ponytail: buffered per line, not per token, because a citation marker
        # can only be recognised once the line around it is complete.
        full_response = ""
        buffer = ""
        
        try:
            async for chunk in self.chain.astream(chain_input):
                buffer += chunk
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    cleaned = _scrub_stream_line(line)
                    if cleaned is not None:
                        full_response += cleaned + "\n"
                        yield cleaned + "\n"
            
            tail = strip_source_mentions(buffer)
            if tail:
                full_response += tail
                yield tail
            
            full_response = full_response.strip()
            
            if sources is not None:
                sources.extend(SourceDocument.from_retrieved_doc(d) for d in retrieved_docs)
            
            # After streaming completes, add to memory
            self.memory.add_exchange(session_id, question, full_response)
            
            self.logger.info(
                "streaming_chat_completed",
                session_id=session_id,
                answer_length=len(full_response),
            )
            
        except Exception as e:
            self.logger.error(
                "streaming_chat_failed",
                session_id=session_id,
                error=str(e),
                exc_info=True,
            )
            raise
    
    def clear_session(self, session_id: str) -> None:
        """
        Clear conversation history for a session.
        
        Args:
            session_id: Session identifier
        """
        self.memory.clear_session(session_id)
        self.logger.info("cleared_session", session_id=session_id)


class SimpleRAGChain(LoggerMixin):
    """
    Simple RAG chain without conversation memory.
    
    Use this for one-off questions that don't require conversation history.
    """
    
    def __init__(
        self,
        llm: BaseChatModel,
        retriever: RAGRetriever,
        use_mmr: bool = False,
    ):
        """
        Initialize simple RAG chain.
        
        Args:
            llm: LangChain chat model
            retriever: RAG retriever
            use_mmr: Whether to use MMR (default: False)
        """
        super().__init__()
        
        self.llm = llm
        self.retriever = retriever
        self.use_mmr = use_mmr
        self.chain = self._build_chain()
        
        self.logger.info(
            "initialized_simple_rag_chain",
            llm_model=getattr(llm, "model_name", "unknown"),
            use_mmr=use_mmr,
        )
    
    def _build_chain(self) -> Runnable:
        """Build simple RAG chain without history."""
        from src.chat.prompts import RAG_PROMPT
        
        # Use RunnableLambda with afunc for async retrieval
        async def retrieve_context(x: Dict[str, Any]) -> str:
            return await self._retrieve_and_format(x["question"], x["retrieved_docs"])
        
        chain = (
            RunnableParallel({
                "context": RunnableLambda(func=lambda x: "", afunc=retrieve_context),
                "question": lambda x: x["question"],
            })
            | RAG_PROMPT
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    async def _retrieve_and_format(
        self, query: str, retrieved_docs: List[RetrievedDocument]
    ) -> str:
        """Retrieve and format documents."""
        # Use the async retrieve method - handles MMR internally
        docs = await self.retriever.retrieve(query)
        
        retrieved_docs.extend(docs)
        
        from langchain_core.documents import Document
        lc_docs = [
            Document(page_content=doc.content, metadata=doc.metadata)
            for doc in docs
        ]
        
        return format_docs_for_context(lc_docs)
    
    async def ask(self, question: str) -> ChatResponse:
        """
        Ask a question without conversation history.
        
        Args:
            question: User's question
            
        Returns:
            ChatResponse with answer and sources
        """
        self.logger.info(
            "processing_simple_question",
            question_length=len(question),
        )
        
        try:
            retrieved_docs: List[RetrievedDocument] = []
            answer = strip_source_mentions(
                await self.chain.ainvoke(
                    {"question": question, "retrieved_docs": retrieved_docs}
                )
            )
            
            sources = [
                SourceDocument.from_retrieved_doc(doc) for doc in retrieved_docs
            ]
            
            response = ChatResponse(
                answer=answer,
                sources=sources,
                session_id="one-off",
            )
            
            self.logger.info(
                "simple_response_generated",
                answer_length=len(answer),
                source_count=len(sources),
            )
            
            return response
            
        except Exception as e:
            self.logger.error(
                "simple_question_failed",
                error=str(e),
                exc_info=True,
            )
            raise


__all__ = [
    "RAGChatChain",
    "SimpleRAGChain",
    "ChatResponse",
    "SourceDocument",
]
