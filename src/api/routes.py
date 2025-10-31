"""
API routes for the Research Paper RAG system.
Follows README specification strictly.
"""

from fastapi import APIRouter
from .papers import router as papers_router
from .queries import router as queries_router
from .analytics import router as analytics_router

# Create main API router
api_router = APIRouter()

# Include sub-routers with README-compliant paths
# Papers: /api/papers
api_router.include_router(
    papers_router,
    prefix="/papers",
    tags=["papers"]
)

# Query endpoint: /api/query (singular, as per README)
# History endpoint: /api/queries/history
api_router.include_router(
    queries_router,
    prefix="",  # No prefix to allow both /query and /queries/history
    tags=["queries"]
)

# Analytics: /api/analytics
api_router.include_router(
    analytics_router,
    prefix="/analytics",
    tags=["analytics"]
)