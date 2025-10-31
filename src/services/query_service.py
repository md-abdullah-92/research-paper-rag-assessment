"""
Query Service for managing query history and analytics.
"""

import logging
import json
from typing import List, Optional
from datetime import datetime

from models import (
    QueryRequest, QueryResponse, QueryHistory, QueryType,
    DifficultyLevel, QueryFeedbackRequest
)
from database.connection import get_postgres_pool

logger = logging.getLogger(__name__)


class QueryService:
    """Service for managing queries and query history."""
    
    def __init__(self):
        pass
    
    async def save_query(
        self,
        request: QueryRequest,
        response: QueryResponse
    ) -> int:
        """
        Save a query and its response to the database.
        
        Args:
            request: Original query request
            response: Query response
            
        Returns:
            Query ID
        """
        try:
            pool = get_postgres_pool()
            
            # Determine query type
            query_type = self._classify_query_type(request)
            
            # Determine difficulty (simplified)
            difficulty = self._estimate_difficulty(request, response)
            
            # Extract paper IDs from citations
            papers_referenced = []
            if response.citations:
                papers_referenced = list(set(c.paper_id for c in response.citations))
            elif request.paper_ids:
                papers_referenced = request.paper_ids
            
            # Prepare citations as JSON
            citations_json = [
                {
                    "paper_title": c.paper_title,
                    "paper_id": c.paper_id,
                    "section": c.section,
                    "page": c.page,
                    "relevance_score": c.relevance_score,
                    "text_snippet": c.text_snippet
                }
                for c in response.citations
            ]
            
            async with pool.acquire() as conn:
                query_id = await conn.fetchval(
                    """
                    INSERT INTO queries (
                        question, query_type, difficulty, papers_referenced,
                        response_time_ms, confidence, answer, citations, created_at
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    RETURNING id
                    """,
                    request.question, query_type.value, difficulty.value,
                    papers_referenced, response.response_time_ms, response.confidence,
                    response.answer, json.dumps(citations_json), response.created_at
                )
            
            logger.info(f"Saved query {query_id} to database")
            return query_id
            
        except Exception as e:
            logger.error(f"Error saving query: {str(e)}")
            return -1
    
    def _classify_query_type(self, request: QueryRequest) -> QueryType:
        """Classify the type of query."""
        if request.paper_ids and len(request.paper_ids) == 1:
            return QueryType.SINGLE_PAPER
        elif request.paper_ids and len(request.paper_ids) > 1:
            return QueryType.MULTI_PAPER
        else:
            return QueryType.CROSS_DOMAIN
    
    def _estimate_difficulty(
        self,
        request: QueryRequest,
        response: QueryResponse
    ) -> DifficultyLevel:
        """Estimate query difficulty based on various factors."""
        # Simple heuristic based on response time and confidence
        if response.response_time_ms > 5000 or response.confidence < 0.6:
            return DifficultyLevel.HARD
        elif response.response_time_ms > 2000 or response.confidence < 0.8:
            return DifficultyLevel.MEDIUM
        else:
            return DifficultyLevel.EASY
    
    async def get_query_history(
        self,
        skip: int = 0,
        limit: int = 50
    ) -> List[QueryHistory]:
        """
        Get query history.
        
        Args:
            skip: Number of queries to skip
            limit: Maximum number of queries to return
            
        Returns:
            List of query history records
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT 
                        id, question, query_type, difficulty, papers_referenced,
                        response_time_ms, confidence, rating, feedback, created_at
                    FROM queries
                    ORDER BY created_at DESC
                    LIMIT $1 OFFSET $2
                    """,
                    limit, skip
                )
            
            history = []
            for row in rows:
                query = QueryHistory(
                    id=row['id'],
                    question=row['question'],
                    query_type=QueryType(row['query_type']) if row['query_type'] else None,
                    difficulty=DifficultyLevel(row['difficulty']) if row['difficulty'] else None,
                    papers_referenced=row['papers_referenced'] or [],
                    response_time_ms=row['response_time_ms'],
                    confidence=row['confidence'],
                    rating=row['rating'],
                    feedback=row['feedback'],
                    created_at=row['created_at']
                )
                history.append(query)
            
            return history
            
        except Exception as e:
            logger.error(f"Error getting query history: {str(e)}")
            return []
    
    async def get_query_result(self, query_id: int) -> Optional[QueryResponse]:
        """
        Get a specific query result.
        
        Args:
            query_id: ID of the query
            
        Returns:
            Query response or None
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT 
                        id, answer, citations, response_time_ms, 
                        confidence, created_at
                    FROM queries
                    WHERE id = $1
                    """,
                    query_id
                )
            
            if not row:
                return None
            
            # Parse citations from JSON
            from models import Citation
            citations = []
            if row['citations']:
                for c in row['citations']:
                    citation = Citation(
                        paper_title=c['paper_title'],
                        paper_id=c['paper_id'],
                        section=c.get('section'),
                        page=c.get('page'),
                        relevance_score=c['relevance_score'],
                        text_snippet=c['text_snippet']
                    )
                    citations.append(citation)
            
            # Get sources used
            sources_used = list(set(c.paper_title for c in citations))
            
            response = QueryResponse(
                query_id=row['id'],
                answer=row['answer'],
                citations=citations,
                sources_used=sources_used,
                confidence=row['confidence'],
                response_time_ms=row['response_time_ms'],
                created_at=row['created_at']
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Error getting query result {query_id}: {str(e)}")
            return None
    
    async def submit_feedback(
        self,
        query_id: int,
        feedback: QueryFeedbackRequest
    ) -> bool:
        """
        Submit feedback for a query.
        
        Args:
            query_id: ID of the query
            feedback: Feedback data
            
        Returns:
            True if successful
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                result = await conn.execute(
                    """
                    UPDATE queries
                    SET rating = $1, feedback = $2
                    WHERE id = $3
                    """,
                    feedback.rating, feedback.feedback, query_id
                )
            
            # Check if any row was updated
            if result == "UPDATE 0":
                return False
            
            logger.info(f"Saved feedback for query {query_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error submitting feedback for query {query_id}: {str(e)}")
            return False
    
    async def delete_query(self, query_id: int) -> bool:
        """
        Delete a query from history.
        
        Args:
            query_id: ID of the query to delete
            
        Returns:
            True if successful
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                result = await conn.execute(
                    "DELETE FROM queries WHERE id = $1",
                    query_id
                )
            
            # Check if any row was deleted
            if result == "DELETE 0":
                return False
            
            logger.info(f"Deleted query {query_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting query {query_id}: {str(e)}")
            return False
    
    async def get_queries_for_paper(
        self,
        paper_id: int,
        limit: int = 20
    ) -> List[QueryHistory]:
        """
        Get queries that referenced a specific paper.
        
        Args:
            paper_id: ID of the paper
            limit: Maximum number of queries to return
            
        Returns:
            List of queries
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT 
                        id, question, query_type, difficulty, papers_referenced,
                        response_time_ms, confidence, rating, feedback, created_at
                    FROM queries
                    WHERE $1 = ANY(papers_referenced)
                    ORDER BY created_at DESC
                    LIMIT $2
                    """,
                    paper_id, limit
                )
            
            history = []
            for row in rows:
                query = QueryHistory(
                    id=row['id'],
                    question=row['question'],
                    query_type=QueryType(row['query_type']) if row['query_type'] else None,
                    difficulty=DifficultyLevel(row['difficulty']) if row['difficulty'] else None,
                    papers_referenced=row['papers_referenced'] or [],
                    response_time_ms=row['response_time_ms'],
                    confidence=row['confidence'],
                    rating=row['rating'],
                    feedback=row['feedback'],
                    created_at=row['created_at']
                )
                history.append(query)
            
            return history
            
        except Exception as e:
            logger.error(f"Error getting queries for paper {paper_id}: {str(e)}")
            return []
