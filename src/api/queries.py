"""
Query API endpoints - Following README specification strictly.
"""

from fastapi import APIRouter, HTTPException, Depends
from typing import List
import logging

from models import QueryRequest, QueryResponse, QueryHistory, QueryFeedbackRequest
from services.rag_service import RAGService
from services.query_service import QueryService

logger = logging.getLogger(__name__)
router = APIRouter()

# Dependency injection
def get_rag_service() -> RAGService:
    return RAGService()

def get_query_service() -> QueryService:
    return QueryService()


# README specifies: POST /api/query
@router.post("/query", response_model=QueryResponse)
async def query_papers(
    request: QueryRequest,
    rag_service: RAGService = Depends(get_rag_service),
    query_service: QueryService = Depends(get_query_service)
):
    """
    Query research papers using RAG.
    
    Per README specification:
    POST /api/query
    {
      "question": "What methodology was used in the transformer paper?",
      "top_k": 5,
      "paper_ids": [1, 3]  // optional: limit to specific papers
    }
    
    - **question**: The question to ask
    - **top_k**: Number of top results to retrieve (1-20)
    - **paper_ids**: Optional list of specific paper IDs to search in
    - **confidence_threshold**: Minimum confidence threshold (0.0-1.0)
    """
    try:
        logger.info(f"Processing query: {request.question[:50]}...")
        
        # Process the query using RAG
        response = await rag_service.process_query(request)
        
        # Save query to history
        await query_service.save_query(request, response)
        
        logger.info(f"Query processed successfully. Response time: {response.response_time_ms}ms")
        return response
        
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process query: {str(e)}")


# README specifies: GET /api/queries/history
@router.get("/queries/history", response_model=List[QueryHistory])
async def get_query_history(
    skip: int = 0,
    limit: int = 50,
    query_service: QueryService = Depends(get_query_service)
):
    """
    Get query history.
    
    Per README specification: GET /api/queries/history
    
    - **skip**: Number of queries to skip (for pagination)
    - **limit**: Maximum number of queries to return
    """
    try:
        return await query_service.get_query_history(skip=skip, limit=limit)
    except Exception as e:
        logger.error(f"Error getting query history: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get query history")


# Additional helper endpoints (not in README but useful)
@router.get("/queries/{query_id}", response_model=QueryResponse)
async def get_query_result(
    query_id: int,
    query_service: QueryService = Depends(get_query_service)
):
    """
    Get details of a specific query result.
    
    - **query_id**: ID of the query to retrieve
    """
    try:
        query = await query_service.get_query_result(query_id)
        if not query:
            raise HTTPException(status_code=404, detail="Query not found")
        return query
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting query {query_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get query")


@router.post("/{query_id}/feedback")
async def submit_feedback(
    query_id: int,
    feedback: QueryFeedbackRequest,
    query_service: QueryService = Depends(get_query_service)
):
    """
    Submit feedback for a query result.
    
    - **query_id**: ID of the query
    - **rating**: Rating from 1-5
    - **feedback**: Optional text feedback
    """
    try:
        success = await query_service.submit_feedback(query_id, feedback)
        if not success:
            raise HTTPException(status_code=404, detail="Query not found")
        
        return {"message": "Feedback submitted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error submitting feedback for query {query_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to submit feedback")


@router.delete("/{query_id}")
async def delete_query(
    query_id: int,
    query_service: QueryService = Depends(get_query_service)
):
    """
    Delete a query from history.
    
    - **query_id**: ID of the query to delete
    """
    try:
        success = await query_service.delete_query(query_id)
        if not success:
            raise HTTPException(status_code=404, detail="Query not found")
        
        return {"message": f"Query {query_id} deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting query {query_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to delete query")