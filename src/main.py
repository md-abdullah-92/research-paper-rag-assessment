"""
Main FastAPI application entry point.
"""

import sys
import os

# Add the project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from contextlib import asynccontextmanager
import logging

try:
    from config.settings import settings
    from api.routes import api_router
    from database.connection import initialize_database
    from utils.logger import setup_logging
except ImportError as e:
    print(f"Import error: {e}")
    print("Starting with minimal configuration...")
    
    # Minimal settings for testing
    class MinimalSettings:
        HOST = "0.0.0.0"
        PORT = 8000
        DEBUG = True
        ALLOWED_ORIGINS = ["*"]
        
        @staticmethod
        def get_current_time():
            from datetime import datetime
            return datetime.now().isoformat()
    
    settings = MinimalSettings()
    api_router = None
    
    def setup_logging():
        logging.basicConfig(level=logging.INFO)
    
    async def initialize_database():
        print("Database initialization skipped - using minimal mode")


# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("Starting Research Paper RAG System...")
    
    # Initialize database connections
    await initialize_database()
    
    yield
    
    logger.info("Shutting down Research Paper RAG System...")


# Create FastAPI app
app = FastAPI(
    title="Research Paper RAG System",
    description="A production-ready RAG system for querying academic papers",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
if api_router:
    app.include_router(api_router, prefix="/api")

# Add endpoints for frontend
try:
    from api.endpoints import router as endpoints_router
    app.include_router(endpoints_router)
except ImportError:
    logger.warning("Could not import endpoints router")


@app.get("/")
async def root():
    """Root endpoint for health check."""
    return {
        "message": "Research Paper RAG System",
        "version": "1.0.0",
        "status": "healthy"
    }


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Global exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


if __name__ == "__main__":
    logger.info("Starting server directly...")
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info" if not settings.DEBUG else "debug"
    )