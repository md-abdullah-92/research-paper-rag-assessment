"""
Database connection and initialization.
Supports PostgreSQL and Qdrant vector database.
"""

import logging
from typing import Optional
import asyncpg
from qdrant_client import QdrantClient
from qdrant_client.http import models

from config.settings import settings

logger = logging.getLogger(__name__)

# Global connection instances
postgres_pool: Optional[asyncpg.Pool] = None
qdrant_client: Optional[QdrantClient] = None


async def initialize_database():
    """Initialize all database connections."""
    global postgres_pool, qdrant_client
    
    try:
        # Initialize PostgreSQL connection pool
        logger.info("Initializing PostgreSQL connection...")
        postgres_pool = await asyncpg.create_pool(settings.DATABASE_URL)
        await test_postgres_connection()
        await create_postgres_tables()
        
        # Initialize Qdrant client
        logger.info("Initializing Qdrant connection...")
        qdrant_client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT
        )
        await initialize_qdrant_collection()
        
        logger.info("All database connections initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize databases: {str(e)}")
        raise


async def test_postgres_connection():
    """Test PostgreSQL connection."""
    if postgres_pool:
        async with postgres_pool.acquire() as conn:
            result = await conn.fetchval('SELECT 1')
            if result == 1:
                logger.info("PostgreSQL connection successful")
            else:
                raise Exception("PostgreSQL connection test failed")


async def initialize_qdrant_collection():
    """Initialize Qdrant collection for paper embeddings."""
    if not qdrant_client:
        raise Exception("Qdrant client not initialized")
    
    collection_name = settings.QDRANT_COLLECTION_NAME
    
    try:
        # Check if collection exists
        collections = qdrant_client.get_collections()
        collection_exists = any(
            col.name == collection_name 
            for col in collections.collections
        )
        
        if not collection_exists:
            logger.info(f"Creating Qdrant collection: {collection_name}")
            
            # Create collection with vector configuration
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=settings.EMBEDDING_DIMENSION,
                    distance=models.Distance.COSINE
                )
            )
            
            logger.info(f"Qdrant collection '{collection_name}' created successfully")
        else:
            logger.info(f"Qdrant collection '{collection_name}' already exists")
            
        # Test the connection
        info = qdrant_client.get_collection(collection_name)
        logger.info(f"Qdrant collection info: {info.config.params.vectors}")
        
    except Exception as e:
        logger.error(f"Failed to initialize Qdrant collection: {str(e)}")
        raise


def get_postgres_pool() -> asyncpg.Pool:
    """Get PostgreSQL connection pool."""
    if not postgres_pool:
        raise Exception("PostgreSQL pool not initialized")
    return postgres_pool


def get_qdrant_client() -> QdrantClient:
    """Get Qdrant client."""
    if not qdrant_client:
        raise Exception("Qdrant client not initialized")
    return qdrant_client


async def close_connections():
    """Close all database connections."""
    global postgres_pool, qdrant_client
    
    try:
        if postgres_pool:
            await postgres_pool.close()
            logger.info("PostgreSQL connection closed")
            
        if qdrant_client:
            qdrant_client.close()
            logger.info("Qdrant connection closed")
            
    except Exception as e:
        logger.error(f"Error closing database connections: {str(e)}")


# SQL schema for PostgreSQL tables
POSTGRES_SCHEMA = """
-- Papers table
CREATE TABLE IF NOT EXISTS papers (
    id SERIAL PRIMARY KEY,
    title VARCHAR(500),
    authors TEXT[],
    year INTEGER,
    doi VARCHAR(255),
    abstract TEXT,
    file_path VARCHAR(1000) NOT NULL,
    file_size BIGINT NOT NULL,
    page_count INTEGER DEFAULT 0,
    status VARCHAR(50) DEFAULT 'pending',
    chunk_count INTEGER DEFAULT 0,
    embedding_count INTEGER DEFAULT 0,
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    processed_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Queries table
CREATE TABLE IF NOT EXISTS queries (
    id SERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    query_type VARCHAR(50),
    difficulty VARCHAR(20),
    papers_referenced INTEGER[],
    response_time_ms INTEGER NOT NULL,
    confidence FLOAT DEFAULT 0.0,
    answer TEXT,
    citations JSONB,
    rating INTEGER CHECK (rating >= 1 AND rating <= 5),
    feedback TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Processing jobs table
CREATE TABLE IF NOT EXISTS processing_jobs (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    job_type VARCHAR(100) NOT NULL,
    status VARCHAR(50) DEFAULT 'pending',
    progress FLOAT DEFAULT 0.0,
    error_message TEXT,
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP
);

-- Indexes for better performance
CREATE INDEX IF NOT EXISTS idx_papers_status ON papers(status);
CREATE INDEX IF NOT EXISTS idx_papers_uploaded_at ON papers(uploaded_at);
CREATE INDEX IF NOT EXISTS idx_queries_created_at ON queries(created_at);
CREATE INDEX IF NOT EXISTS idx_queries_papers_referenced ON queries USING GIN(papers_referenced);
CREATE INDEX IF NOT EXISTS idx_processing_jobs_status ON processing_jobs(status);
"""


async def create_postgres_tables():
    """Create PostgreSQL tables if they don't exist."""
    if not postgres_pool:
        return
    
    try:
        async with postgres_pool.acquire() as conn:
            await conn.execute(POSTGRES_SCHEMA)
        logger.info("PostgreSQL tables created/verified successfully")
    except Exception as e:
        logger.error(f"Failed to create PostgreSQL tables: {str(e)}")
        raise