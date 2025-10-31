"""
Analytics service for generating system statistics and insights.
"""

import logging
from typing import List, Dict, Any
from datetime import datetime, timedelta

from models import AnalyticsResponse, QueryHistory
from database.connection import get_postgres_pool, get_qdrant_client
from services.query_service import QueryService

logger = logging.getLogger(__name__)


class AnalyticsService:
    """Service for analytics and system insights."""
    
    def __init__(self):
        self.query_service = QueryService()
    
    async def get_comprehensive_analytics(self) -> AnalyticsResponse:
        """
        Get comprehensive analytics about the system.
        
        Returns:
            Analytics response with all metrics
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                # Get total papers
                total_papers = await conn.fetchval(
                    "SELECT COUNT(*) FROM papers"
                )
                
                # Get total queries
                total_queries = await conn.fetchval(
                    "SELECT COUNT(*) FROM queries"
                )
                
                # Get average response time
                avg_response_time = await conn.fetchval(
                    "SELECT AVG(response_time_ms) FROM queries"
                )
            
            # Get popular topics
            popular_topics = await self.get_popular_topics(limit=10)
            
            # Get recent activity
            recent_activity = await self.query_service.get_query_history(skip=0, limit=10)
            
            # Get system health
            system_health = await self.get_system_health()
            
            analytics = AnalyticsResponse(
                total_papers=total_papers or 0,
                total_queries=total_queries or 0,
                avg_response_time_ms=float(avg_response_time) if avg_response_time else 0.0,
                popular_topics=popular_topics,
                recent_activity=recent_activity,
                system_health=system_health
            )
            
            return analytics
            
        except Exception as e:
            logger.error(f"Error getting comprehensive analytics: {str(e)}")
            # Return empty analytics on error
            return AnalyticsResponse(
                total_papers=0,
                total_queries=0,
                avg_response_time_ms=0.0,
                popular_topics=[],
                recent_activity=[],
                system_health={"status": "error"}
            )
    
    async def get_popular_topics(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get most popular query topics.
        
        Args:
            limit: Maximum number of topics to return
            
        Returns:
            List of popular topics with counts
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                # Get most common question patterns (simplified)
                rows = await conn.fetch(
                    """
                    SELECT 
                        LEFT(question, 50) as topic,
                        COUNT(*) as count,
                        AVG(confidence) as avg_confidence
                    FROM queries
                    GROUP BY LEFT(question, 50)
                    ORDER BY count DESC
                    LIMIT $1
                    """,
                    limit
                )
            
            topics = []
            for row in rows:
                topics.append({
                    "topic": row['topic'],
                    "count": row['count'],
                    "avg_confidence": float(row['avg_confidence'])
                })
            
            return topics
            
        except Exception as e:
            logger.error(f"Error getting popular topics: {str(e)}")
            return []
    
    async def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Get system performance metrics.
        
        Returns:
            Performance metrics dictionary
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                # Get response time statistics
                response_time_stats = await conn.fetchrow(
                    """
                    SELECT 
                        AVG(response_time_ms) as avg_time,
                        MIN(response_time_ms) as min_time,
                        MAX(response_time_ms) as max_time,
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY response_time_ms) as median_time,
                        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY response_time_ms) as p95_time
                    FROM queries
                    WHERE created_at > NOW() - INTERVAL '24 hours'
                    """
                )
                
                # Get success rate (queries with confidence > 0.7)
                success_rate = await conn.fetchval(
                    """
                    SELECT 
                        CAST(COUNT(*) FILTER (WHERE confidence >= 0.7) AS FLOAT) / 
                        NULLIF(COUNT(*), 0) * 100
                    FROM queries
                    WHERE created_at > NOW() - INTERVAL '24 hours'
                    """
                )
                
                # Get average rating
                avg_rating = await conn.fetchval(
                    """
                    SELECT AVG(rating)
                    FROM queries
                    WHERE rating IS NOT NULL
                    AND created_at > NOW() - INTERVAL '24 hours'
                    """
                )
            
            metrics = {
                "response_time": {
                    "avg_ms": float(response_time_stats['avg_time']) if response_time_stats['avg_time'] else 0.0,
                    "min_ms": int(response_time_stats['min_time']) if response_time_stats['min_time'] else 0,
                    "max_ms": int(response_time_stats['max_time']) if response_time_stats['max_time'] else 0,
                    "median_ms": float(response_time_stats['median_time']) if response_time_stats['median_time'] else 0.0,
                    "p95_ms": float(response_time_stats['p95_time']) if response_time_stats['p95_time'] else 0.0
                },
                "success_rate": float(success_rate) if success_rate else 0.0,
                "avg_rating": float(avg_rating) if avg_rating else 0.0,
                "period": "last_24_hours"
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error getting performance metrics: {str(e)}")
            return {
                "response_time": {"avg_ms": 0.0},
                "success_rate": 0.0,
                "avg_rating": 0.0
            }
    
    async def get_paper_analytics(self) -> Dict[str, Any]:
        """
        Get analytics about paper usage.
        
        Returns:
            Paper analytics dictionary
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                # Get most queried papers
                most_queried = await conn.fetch(
                    """
                    SELECT 
                        p.id,
                        p.title,
                        COUNT(q.id) as query_count,
                        AVG(q.confidence) as avg_confidence
                    FROM papers p
                    LEFT JOIN queries q ON p.id = ANY(q.papers_referenced)
                    GROUP BY p.id, p.title
                    ORDER BY query_count DESC
                    LIMIT 10
                    """
                )
                
                # Get paper status distribution
                status_dist = await conn.fetch(
                    """
                    SELECT status, COUNT(*) as count
                    FROM papers
                    GROUP BY status
                    """
                )
                
                # Get total chunks and embeddings
                totals = await conn.fetchrow(
                    """
                    SELECT 
                        SUM(chunk_count) as total_chunks,
                        SUM(embedding_count) as total_embeddings
                    FROM papers
                    """
                )
            
            analytics = {
                "most_queried_papers": [
                    {
                        "paper_id": row['id'],
                        "title": row['title'],
                        "query_count": row['query_count'],
                        "avg_confidence": float(row['avg_confidence']) if row['avg_confidence'] else 0.0
                    }
                    for row in most_queried
                ],
                "status_distribution": {
                    row['status']: row['count']
                    for row in status_dist
                },
                "total_chunks": int(totals['total_chunks']) if totals['total_chunks'] else 0,
                "total_embeddings": int(totals['total_embeddings']) if totals['total_embeddings'] else 0
            }
            
            return analytics
            
        except Exception as e:
            logger.error(f"Error getting paper analytics: {str(e)}")
            return {
                "most_queried_papers": [],
                "status_distribution": {},
                "total_chunks": 0,
                "total_embeddings": 0
            }
    
    async def get_system_health(self) -> Dict[str, Any]:
        """
        Get system health status.
        
        Returns:
            System health dictionary
        """
        health = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "services": {}
        }
        
        # Check PostgreSQL
        try:
            pool = get_postgres_pool()
            async with pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            health["services"]["postgresql"] = "healthy"
        except Exception as e:
            health["services"]["postgresql"] = f"unhealthy: {str(e)}"
            health["status"] = "degraded"
        
        # Check Qdrant
        try:
            qdrant_client = get_qdrant_client()
            collections = qdrant_client.get_collections()
            health["services"]["qdrant"] = "healthy"
            health["services"]["qdrant_collections"] = len(collections.collections)
        except Exception as e:
            health["services"]["qdrant"] = f"unhealthy: {str(e)}"
            health["status"] = "degraded"
        
        return health
    
    async def get_query_trends(
        self,
        days: int = 7
    ) -> Dict[str, Any]:
        """
        Get query trends over time.
        
        Args:
            days: Number of days to analyze
            
        Returns:
            Trends data
        """
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                # Get daily query counts
                daily_counts = await conn.fetch(
                    """
                    SELECT 
                        DATE(created_at) as date,
                        COUNT(*) as count,
                        AVG(confidence) as avg_confidence,
                        AVG(response_time_ms) as avg_response_time
                    FROM queries
                    WHERE created_at > NOW() - INTERVAL '%s days'
                    GROUP BY DATE(created_at)
                    ORDER BY date
                    """ % days
                )
            
            trends = {
                "daily_stats": [
                    {
                        "date": row['date'].isoformat(),
                        "query_count": row['count'],
                        "avg_confidence": float(row['avg_confidence']),
                        "avg_response_time_ms": float(row['avg_response_time'])
                    }
                    for row in daily_counts
                ],
                "period_days": days
            }
            
            return trends
            
        except Exception as e:
            logger.error(f"Error getting query trends: {str(e)}")
            return {
                "daily_stats": [],
                "period_days": days
            }
