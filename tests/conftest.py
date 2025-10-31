"""
Test configuration and utilities.
"""

import pytest
import asyncio
from typing import AsyncGenerator

from fastapi.testclient import TestClient
from src.main import app
from src.database.connection import initialize_database, close_connections


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
async def setup_database():
    """Setup test database."""
    await initialize_database()
    yield
    await close_connections()


@pytest.fixture
def sample_pdf_path():
    """Path to a sample PDF for testing."""
    return "sample_papers/paper_1.pdf"


@pytest.fixture
def sample_query():
    """Sample query for testing."""
    return {
        "question": "What is the main contribution of this paper?",
        "top_k": 3,
        "include_citations": True
    }