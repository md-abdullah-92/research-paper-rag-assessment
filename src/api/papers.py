"""
Papers API endpoints.
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from typing import List, Optional
import logging

from models import PaperInfo, PaperUploadRequest, PaperStats
from services.pdf_processor import PDFProcessor
from services.paper_service import PaperService

logger = logging.getLogger(__name__)
router = APIRouter()

# Dependency injection
def get_pdf_processor() -> PDFProcessor:
    return PDFProcessor()

def get_paper_service() -> PaperService:
    return PaperService()


@router.post("/upload", response_model=PaperInfo)
async def upload_paper(
    file: UploadFile = File(...),
    metadata: Optional[PaperUploadRequest] = None,
    pdf_processor: PDFProcessor = Depends(get_pdf_processor),
    paper_service: PaperService = Depends(get_paper_service)
):
    """
    Upload and process a research paper PDF.
    
    - **file**: PDF file to upload
    - **metadata**: Optional paper metadata (title, authors, year, etc.)
    """
    try:
        logger.info(f"Uploading paper: {file.filename}")
        
        # Validate file type
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed")
        
        # Process the paper
        paper_info = await paper_service.upload_paper(file, metadata)
        
        logger.info(f"Successfully uploaded paper with ID: {paper_info.id}")
        return paper_info
        
    except Exception as e:
        logger.error(f"Error uploading paper: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to upload paper: {str(e)}")


@router.get("/", response_model=List[PaperInfo])
async def list_papers(
    skip: int = 0,
    limit: int = 100,
    paper_service: PaperService = Depends(get_paper_service)
):
    """
    Get list of all uploaded papers.
    
    - **skip**: Number of papers to skip (for pagination)
    - **limit**: Maximum number of papers to return
    """
    try:
        return await paper_service.list_papers(skip=skip, limit=limit)
    except Exception as e:
        logger.error(f"Error listing papers: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to list papers")


@router.get("/{paper_id}", response_model=PaperInfo)
async def get_paper(
    paper_id: int,
    paper_service: PaperService = Depends(get_paper_service)
):
    """
    Get details of a specific paper.
    
    - **paper_id**: ID of the paper to retrieve
    """
    try:
        paper = await paper_service.get_paper(paper_id)
        if not paper:
            raise HTTPException(status_code=404, detail="Paper not found")
        return paper
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting paper {paper_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get paper")


@router.delete("/{paper_id}")
async def delete_paper(
    paper_id: int,
    paper_service: PaperService = Depends(get_paper_service)
):
    """
    Delete a paper and its associated vectors.
    
    - **paper_id**: ID of the paper to delete
    """
    try:
        success = await paper_service.delete_paper(paper_id)
        if not success:
            raise HTTPException(status_code=404, detail="Paper not found")
        
        return {"message": f"Paper {paper_id} deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting paper {paper_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to delete paper")


@router.get("/{paper_id}/stats", response_model=PaperStats)
async def get_paper_stats(
    paper_id: int,
    paper_service: PaperService = Depends(get_paper_service)
):
    """
    Get statistics for a specific paper.
    
    - **paper_id**: ID of the paper
    """
    try:
        stats = await paper_service.get_paper_stats(paper_id)
        if not stats:
            raise HTTPException(status_code=404, detail="Paper not found")
        return stats
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting stats for paper {paper_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get paper stats")


@router.post("/{paper_id}/reprocess")
async def reprocess_paper(
    paper_id: int,
    paper_service: PaperService = Depends(get_paper_service)
):
    """
    Reprocess a paper (re-extract text and regenerate embeddings).
    
    - **paper_id**: ID of the paper to reprocess
    """
    try:
        success = await paper_service.reprocess_paper(paper_id)
        if not success:
            raise HTTPException(status_code=404, detail="Paper not found")
        
        return {"message": f"Paper {paper_id} reprocessing started"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reprocessing paper {paper_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to reprocess paper")