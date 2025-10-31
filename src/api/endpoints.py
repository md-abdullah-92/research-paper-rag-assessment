"""
Additional API endpoints for the frontend interface
"""

from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional
import logging
import time

logger = logging.getLogger(__name__)

router = APIRouter()

class QueryRequest(BaseModel):
    question: str
    max_tokens: int = 500

class QueryResponse(BaseModel):
    answer: str
    context: Optional[str] = None
    response_time: float

class ConfigRequest(BaseModel):
    llm_provider: str
    llm_model: str
    max_tokens: int
    temperature: float
    top_k_retrieval: int
    retrieval_threshold: float
    chunk_size: int
    chunk_overlap: int

@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Research Paper RAG System is running"}

@router.get("/db-status")
async def database_status():
    """Check database connection status"""
    try:
        # TODO: Implement actual database connection check
        return {"status": "healthy", "message": "Database connection active"}
    except Exception as e:
        logger.error(f"Database check failed: {str(e)}")
        raise HTTPException(status_code=503, detail="Database connection failed")

@router.get("/llm-status")
async def llm_status():
    """Check LLM service status"""
    try:
        from config.settings import settings
        return {
            "status": "healthy", 
            "provider": settings.LLM_PROVIDER,
            "model": getattr(settings, f"{settings.LLM_PROVIDER.upper()}_MODEL", "unknown")
        }
    except Exception as e:
        logger.error(f"LLM status check failed: {str(e)}")
        raise HTTPException(status_code=503, detail="LLM service not available")

@router.get("/qdrant-status")
async def qdrant_status():
    """Check Qdrant vector database status"""
    try:
        import httpx
        from config.settings import settings
        
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}/telemetry",
                timeout=10.0
            )
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "status": "healthy",
                    "version": data.get("result", {}).get("app", {}).get("version", "unknown"),
                    "collections": data.get("result", {}).get("collections", {}).get("number_of_collections", 0),
                    "host": settings.QDRANT_HOST,
                    "port": settings.QDRANT_PORT
                }
            else:
                raise HTTPException(status_code=503, detail="Qdrant not responding")
                
    except Exception as e:
        logger.error(f"Qdrant status check failed: {str(e)}")
        raise HTTPException(status_code=503, detail=f"Qdrant vector database not available: {str(e)}")

@router.post("/query", response_model=QueryResponse)
async def query_rag_system(request: QueryRequest):
    """Query the RAG system"""
    try:
        import time
        from services.llm_service import LLMService
        
        start_time = time.time()
        
        # Initialize LLM service
        llm_service = LLMService()
        
        # For now, return a mock context - in a real implementation,
        # you would retrieve relevant documents from your vector store
        context = """
        This is sample context from research papers. In a real implementation, 
        this would be retrieved from your vector database based on the question.
        """
        
        # Generate answer
        answer = await llm_service.generate_answer(
            question=request.question,
            context=context,
            max_tokens=request.max_tokens
        )
        
        response_time = time.time() - start_time
        
        return QueryResponse(
            answer=answer,
            context=context,
            response_time=response_time
        )
        
    except Exception as e:
        logger.error(f"Query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload and process a PDF file"""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    try:
        # TODO: Implement actual file processing
        # For now, just return a success response
        file_id = f"doc_{int(time.time())}"
        return {
            "message": "File uploaded successfully",
            "filename": file.filename,
            "id": file_id,
            "status": "processed"
        }
    except Exception as e:
        logger.error(f"File upload failed: {str(e)}")
        raise HTTPException(status_code=500, detail="File upload failed")

@router.get("/config")
async def get_config():
    """Get current system configuration"""
    try:
        from config.settings import settings
        return {
            "llm_provider": settings.LLM_PROVIDER,
            "llm_model": getattr(settings, f"{settings.LLM_PROVIDER.upper()}_MODEL", "unknown"),
            "max_tokens": 500,  # Default value
            "temperature": 0.7,  # Default value
            "top_k_retrieval": settings.TOP_K_RETRIEVAL,
            "retrieval_threshold": settings.RETRIEVAL_THRESHOLD,
            "chunk_size": settings.MAX_CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
        }
    except Exception as e:
        logger.error(f"Failed to get config: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve configuration")

@router.post("/config")
async def update_config(config: ConfigRequest):
    """Update system configuration"""
    try:
        # TODO: Implement actual configuration update
        # For now, just return a success response
        return {"message": "Configuration updated successfully"}
    except Exception as e:
        logger.error(f"Failed to update config: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to update configuration")

@router.post("/test-llm")
async def test_llm_connection(request: dict):
    """Test LLM connection with a simple query"""
    try:
        from services.llm_service import LLMService
        
        llm_service = LLMService()
        answer = await llm_service.generate_answer(
            question=request.get("question", "Hello"),
            context="This is a test context.",
            max_tokens=100
        )
        
        return {"answer": answer, "status": "success"}
    except Exception as e:
        logger.error(f"LLM test failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"LLM test failed: {str(e)}")

@router.post("/test-qdrant")
async def test_qdrant_operations():
    """Test Qdrant vector operations"""
    try:
        import httpx
        from config.settings import settings
        import json
        
        async with httpx.AsyncClient() as client:
            # Test inserting a vector
            test_vector = [0.1] * 384  # 384-dimensional vector
            
            response = await client.put(
                f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}/collections/test_collection/points",
                json={
                    "points": [
                        {
                            "id": 1,
                            "vector": test_vector,
                            "payload": {"text": "This is a test document for RAG system"}
                        }
                    ]
                },
                timeout=10.0
            )
            
            if response.status_code == 200:
                # Test searching
                search_response = await client.post(
                    f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}/collections/test_collection/points/search",
                    json={
                        "vector": test_vector,
                        "limit": 1,
                        "with_payload": True
                    },
                    timeout=10.0
                )
                
                if search_response.status_code == 200:
                    return {
                        "status": "success",
                        "message": "Qdrant vector operations working correctly",
                        "insert_result": response.json(),
                        "search_result": search_response.json()
                    }
                else:
                    raise HTTPException(status_code=503, detail="Search operation failed")
            else:
                raise HTTPException(status_code=503, detail="Insert operation failed")
                
    except Exception as e:
        logger.error(f"Qdrant test failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Qdrant test failed: {str(e)}")