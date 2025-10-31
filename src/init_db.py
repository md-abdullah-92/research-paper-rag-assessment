"""
Database initialization script
Run this to create database tables if they don't exist
"""

import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.connection import create_postgres_tables, initialize_database
from utils.logger import setup_logging
import logging

setup_logging()
logger = logging.getLogger(__name__)


async def init_db():
    """Initialize database tables."""
    try:
        logger.info("Starting database initialization...")
        
        # Initialize connections
        await initialize_database()
        
        # Create tables
        await create_postgres_tables()
        
        logger.info("✅ Database initialized successfully!")
        
    except Exception as e:
        logger.error(f"❌ Database initialization failed: {str(e)}")
        raise


if __name__ == "__main__":
    asyncio.run(init_db())
