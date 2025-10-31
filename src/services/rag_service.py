"""
RAG (Retrieval-Augmented Generation) service for querying research papers.
"""

import logging
import time
from typing import List, Dict, Any
from datetime import datetime

from models import QueryRequest, QueryResponse, Citation
from services.embedding_service import EmbeddingService
from services.qdrant_service import QdrantService
from services.llm_service import LLMService
from database.connection import get_postgres_pool
from config.settings import settings

logger = logging.getLogger(__name__)


class RAGService:
    """Main RAG service for processing queries against research papers."""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.qdrant_service = QdrantService()
        self.llm_service = LLMService()
    
    async def process_query(self, request: QueryRequest) -> QueryResponse:
        """
        Process a query using the RAG pipeline.
        
        Args:
            request: Query request with question and parameters
            
        Returns:
            Query response with answer and citations
        """
        start_time = time.time()
        query_id = int(time.time() * 1000)  # Simple ID generation
        
        try:
            logger.info(f"Processing query {query_id}: {request.question[:50]}...")
            
            # Step 1: Generate embedding for the query
            query_embedding = await self.embedding_service.generate_embedding(
                request.question
            )
            
            # Step 2: Retrieve relevant chunks from vector database
            relevant_chunks = await self.qdrant_service.search_similar_chunks(
                query_embedding=query_embedding,
                top_k=request.top_k,
                paper_ids=request.paper_ids,
                threshold=request.confidence_threshold
            )
            
            if not relevant_chunks:
                return QueryResponse(
                    query_id=query_id,
                    answer="I couldn't find relevant information to answer your question.",
                    citations=[],
                    sources_used=[],
                    confidence=0.0,
                    response_time_ms=int((time.time() - start_time) * 1000),
                    created_at=datetime.now()
                )
            
            # Step 3: Prepare context for LLM
            context = await self._prepare_context(relevant_chunks, request.question)
            
            # Step 4: Generate answer using LLM
            answer = await self.llm_service.generate_answer(
                question=request.question,
                context=context,
                max_tokens=500
            )
            
            # Step 5: Create citations if requested
            citations = []
            sources_used = []
            
            if request.include_citations:
                citations, sources_used = await self._create_citations(
                    relevant_chunks, answer
                )
            
            # Step 6: Calculate confidence score
            confidence = await self._calculate_confidence(
                relevant_chunks, answer, request.question
            )
            
            response_time_ms = int((time.time() - start_time) * 1000)
            
            response = QueryResponse(
                query_id=query_id,
                answer=answer,
                citations=citations,
                sources_used=sources_used,
                confidence=confidence,
                response_time_ms=response_time_ms,
                created_at=datetime.now()
            )
            
            logger.info(
                f"Query {query_id} processed successfully in {response_time_ms}ms "
                f"with confidence {confidence:.2f}"
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing query {query_id}: {str(e)}")
            return QueryResponse(
                query_id=query_id,
                answer=f"I encountered an error while processing your question: {str(e)}",
                citations=[],
                sources_used=[],
                confidence=0.0,
                response_time_ms=int((time.time() - start_time) * 1000),
                created_at=datetime.now()
            )
    
    async def _prepare_context(
        self, 
        relevant_chunks: List[Dict[str, Any]], 
        question: str
    ) -> str:
        """
        Prepare context from relevant chunks for LLM.
        
        Args:
            relevant_chunks: List of relevant document chunks
            question: Original question
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        # Sort chunks by relevance score
        sorted_chunks = sorted(
            relevant_chunks, 
            key=lambda x: x.get('score', 0), 
            reverse=True
        )
        
        for i, chunk in enumerate(sorted_chunks[:5]):  # Limit to top 5 chunks
            paper_title = chunk.get('paper_title', 'Unknown Paper')
            section = chunk.get('section', 'Content')
            content = chunk.get('content', '')
            
            context_parts.append(
                f"Source {i+1} - {paper_title} ({section}):\n{content}\n"
            )
        
        context = "\n---\n".join(context_parts)
        
        return f"""Based on the following research paper excerpts, please answer the question: "{question}"

{context}

Please provide a comprehensive answer based on the information above. If the information is insufficient, please state that clearly."""
    
    async def _create_citations(
        self, 
        relevant_chunks: List[Dict[str, Any]], 
        answer: str
    ) -> tuple[List[Citation], List[str]]:
        """
        Create citations from relevant chunks.
        
        Args:
            relevant_chunks: List of relevant document chunks
            answer: Generated answer
            
        Returns:
            Tuple of (citations list, sources used list)
        """
        citations = []
        sources_used = set()
        
        for chunk in relevant_chunks:
            paper_title = chunk.get('paper_title', 'Unknown Paper')
            paper_id = chunk.get('paper_id', 0)
            section = chunk.get('section')
            page = chunk.get('page')
            score = chunk.get('score', 0.0)
            content = chunk.get('content', '')
            
            # Create citation
            citation = Citation(
                paper_title=paper_title,
                paper_id=paper_id,
                section=section,
                page=page,
                relevance_score=score,
                text_snippet=content[:200] + "..." if len(content) > 200 else content
            )
            
            citations.append(citation)
            sources_used.add(paper_title)
        
        return citations, list(sources_used)
    
    async def _calculate_confidence(
        self, 
        relevant_chunks: List[Dict[str, Any]], 
        answer: str, 
        question: str
    ) -> float:
        """
        Calculate confidence score for the answer.
        
        Args:
            relevant_chunks: Retrieved chunks
            answer: Generated answer
            question: Original question
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        if not relevant_chunks:
            return 0.0
        
        # Base confidence on average relevance score of retrieved chunks
        avg_relevance = sum(
            chunk.get('score', 0.0) for chunk in relevant_chunks
        ) / len(relevant_chunks)
        
        # Adjust based on number of sources
        source_factor = min(len(relevant_chunks) / 3.0, 1.0)  # Normalize to max 3 sources
        
        # Adjust based on answer length (too short might indicate uncertainty)
        length_factor = min(len(answer.split()) / 50.0, 1.0)  # Normalize to 50 words
        
        # Combine factors
        confidence = (avg_relevance * 0.6 + source_factor * 0.2 + length_factor * 0.2)
        
        return min(max(confidence, 0.0), 1.0)  # Clamp between 0 and 1
    
    async def get_similar_papers(
        self, 
        paper_id: int, 
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Find papers similar to a given paper.
        
        Args:
            paper_id: ID of the reference paper
            top_k: Number of similar papers to return
            
        Returns:
            List of similar papers with similarity scores
        """
        try:
            # Get paper embeddings and find similar ones
            similar_papers = await self.qdrant_service.find_similar_papers(
                paper_id, top_k
            )
            
            return similar_papers
            
        except Exception as e:
            logger.error(f"Error finding similar papers for {paper_id}: {str(e)}")
            return []