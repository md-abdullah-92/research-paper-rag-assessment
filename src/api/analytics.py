"""
Analytics API endpoints.
"""

from fastapi import APIRouter, HTTPException, Depends
from typing import List, Dict, Any
import logging

from models import AnalyticsResponse
from services.analytics_service import AnalyticsService

logger = logging.getLogger(__name__)
router = APIRouter()

# Dependency injection
def get_analytics_service() -> AnalyticsService:
    return AnalyticsService()


@router.get("/", response_model=AnalyticsResponse)
async def get_analytics(
    analytics_service: AnalyticsService = Depends(get_analytics_service)
):
    """
    Get comprehensive analytics about the system.
    
    Returns:
    - Total papers and queries
    - Average response time
    - Popular topics
    - Recent activity
    - System health metrics
    """
    try:
        return await analytics_service.get_comprehensive_analytics()
    except Exception as e:
        logger.error(f"Error getting analytics: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get analytics")


@router.get("/popular", response_model=List[Dict[str, Any]])
async def get_popular_topics(
    limit: int = 10,
    analytics_service: AnalyticsService = Depends(get_analytics_service)
):
    """
    Get most popular query topics.
    
    - **limit**: Maximum number of topics to return
    """
    try:
        return await analytics_service.get_popular_topics(limit=limit)
    except Exception as e:
        logger.error(f"Error getting popular topics: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get popular topics")


@router.get("/performance", response_model=Dict[str, Any])
async def get_performance_metrics(
    analytics_service: AnalyticsService = Depends(get_analytics_service)
):
    """
    Get system performance metrics.
    
    Returns:
    - Average response times
    - Query success rates
    - Error rates
    - System resource usage
    """
    try:
        return await analytics_service.get_performance_metrics()
    except Exception as e:
        logger.error(f"Error getting performance metrics: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get performance metrics")


@router.get("/papers/stats", response_model=Dict[str, Any])
async def get_paper_analytics(
    analytics_service: AnalyticsService = Depends(get_analytics_service)
):
    """
    Get analytics about paper usage and performance.
    
    Returns:
    - Most queried papers
    - Paper performance metrics
    - Content distribution
    """
    try:
        return await analytics_service.get_paper_analytics()
    except Exception as e:
        logger.error(f"Error getting paper analytics: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get paper analytics")


@router.get("/health", response_model=Dict[str, Any])
async def get_system_health(
    analytics_service: AnalyticsService = Depends(get_analytics_service)
):
    """
    Get system health status.
    
    Returns:
    - Database connectivity
    - Vector store status
    - LLM service status
    - Memory and CPU usage
    """
    try:
        return await analytics_service.get_system_health()
    except Exception as e:
        logger.error(f"Error getting system health: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get system health")