"""
Paper management service for handling paper uploads, processing, and retrieval.
"""

import os
import logging
from typing import List, Optional
from datetime import datetime
from fastapi import UploadFile

from models import PaperInfo, PaperUploadRequest, PaperStats, PaperStatus
from services.pdf_processor import PDFProcessor
from services.embedding_service import EmbeddingService
from services.qdrant_service import QdrantService
from database.connection import get_postgres_pool
from config.settings import settings

logger = logging.getLogger(__name__)


class PaperService:
    """Service for managing research papers."""
    
    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.embedding_service = EmbeddingService()
        self.qdrant_service = QdrantService()
        self.upload_dir = settings.UPLOAD_DIR
        
        # Ensure upload directory exists
        os.makedirs(self.upload_dir, exist_ok=True)
    
    async def upload_paper(
        self,
        file: UploadFile,
        metadata: Optional[PaperUploadRequest] = None
    ) -> PaperInfo:
        """
        Upload and process a research paper.
        
        Args:
            file: Uploaded PDF file
            metadata: Optional paper metadata
            
        Returns:
            PaperInfo object with paper details
        """
        try:
            logger.info(f"Starting upload process for: {file.filename}")
            
            # Save uploaded file
            file_path = await self._save_uploaded_file(file)
            
            # Validate PDF
            is_valid = await self.pdf_processor.validate_pdf(file_path)
            if not is_valid:
                os.remove(file_path)
                raise ValueError("Invalid PDF file or insufficient text content")
            
            # Extract text and metadata from PDF
            text_content, pdf_metadata = await self.pdf_processor.extract_text_and_metadata(file_path)
            
            # Prepare paper information - prefer user-provided metadata, fallback to PDF extraction
            title = metadata.title if metadata and metadata.title else pdf_metadata.title or file.filename
            authors = metadata.authors if metadata and metadata.authors else (pdf_metadata.authors if pdf_metadata.authors else [])
            year = metadata.year if metadata and metadata.year else pdf_metadata.year
            doi = metadata.doi if metadata and metadata.doi else pdf_metadata.doi
            abstract = metadata.abstract if metadata and metadata.abstract else None
            
            # Save paper to database
            paper_id = await self._save_paper_to_db(
                title=title,
                authors=authors,
                year=year,
                doi=doi,
                abstract=abstract,
                file_path=file_path,
                file_size=pdf_metadata.file_size,
                page_count=pdf_metadata.page_count
            )
            
            # Process paper in background (chunk, embed, store)
            await self._process_paper(paper_id, text_content, title)
            
            # Get and return paper info
            paper_info = await self.get_paper(paper_id)
            
            logger.info(f"Successfully uploaded and processed paper {paper_id}")
            return paper_info
            
        except Exception as e:
            logger.error(f"Error uploading paper: {str(e)}")
            raise
    
    async def _save_uploaded_file(self, file: UploadFile) -> str:
        """Save uploaded file to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{file.filename}"
        file_path = os.path.join(self.upload_dir, filename)
        
        # Read and save file
        content = await file.read()
        with open(file_path, 'wb') as f:
            f.write(content)
        
        logger.info(f"Saved file to: {file_path}")
        return file_path
    
    async def _save_paper_to_db(
        self,
        title: str,
        authors: List[str],
        year: Optional[int],
        doi: Optional[str],
        abstract: Optional[str],
        file_path: str,
        file_size: int,
        page_count: int
    ) -> int:
        """Save paper metadata to database."""
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                paper_id = await conn.fetchval(
                    """
                    INSERT INTO papers (
                        title, authors, year, doi, abstract, 
                        file_path, file_size, page_count, status, uploaded_at
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    RETURNING id
                    """,
                    title, authors, year, doi, abstract,
                    file_path, file_size, page_count, PaperStatus.PROCESSING.value,
                    datetime.now()
                )
            
            logger.info(f"Saved paper to database with ID: {paper_id}")
            return paper_id
            
        except Exception as e:
            logger.error(f"Error saving paper to database: {str(e)}")
            raise
    
    async def _process_paper(self, paper_id: int, text_content: str, title: str):
        """Process paper: chunk text, generate embeddings, store in vector DB."""
        try:
            logger.info(f"Processing paper {paper_id}")
            
            # Chunk the text
            chunks = await self.pdf_processor.chunk_text(text_content, paper_id)
            
            # Generate embeddings for all chunks
            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = await self.embedding_service.generate_embeddings(chunk_texts)
            
            # Store in Qdrant
            success = await self.qdrant_service.store_embeddings(chunks, embeddings, title)
            
            if success:
                # Update paper status in database
                pool = get_postgres_pool()
                async with pool.acquire() as conn:
                    await conn.execute(
                        """
                        UPDATE papers 
                        SET status = $1, 
                            chunk_count = $2, 
                            embedding_count = $3,
                            processed_at = $4
                        WHERE id = $5
                        """,
                        PaperStatus.COMPLETED.value, len(chunks), len(embeddings),
                        datetime.now(), paper_id
                    )
                
                logger.info(f"Successfully processed paper {paper_id} with {len(chunks)} chunks")
            else:
                raise Exception("Failed to store embeddings")
            
        except Exception as e:
            logger.error(f"Error processing paper {paper_id}: {str(e)}")
            
            # Update status to failed
            try:
                pool = get_postgres_pool()
                async with pool.acquire() as conn:
                    await conn.execute(
                        "UPDATE papers SET status = $1 WHERE id = $2",
                        PaperStatus.FAILED.value, paper_id
                    )
            except:
                pass
    
    async def list_papers(self, skip: int = 0, limit: int = 100) -> List[PaperInfo]:
        """Get list of all papers."""
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT id, title, authors, year, doi, abstract,
                           file_path, file_size, page_count, status,
                           chunk_count, embedding_count, uploaded_at, processed_at
                    FROM papers
                    ORDER BY uploaded_at DESC
                    LIMIT $1 OFFSET $2
                    """,
                    limit, skip
                )
            
            papers = []
            for row in rows:
                paper = PaperInfo(
                    id=row['id'],
                    title=row['title'],
                    authors=row['authors'] or [],
                    year=row['year'],
                    doi=row['doi'],
                    abstract=row['abstract'],
                    file_path=row['file_path'],
                    file_size=row['file_size'],
                    page_count=row['page_count'],
                    status=PaperStatus(row['status']),
                    chunk_count=row['chunk_count'],
                    embedding_count=row['embedding_count'],
                    uploaded_at=row['uploaded_at'],
                    processed_at=row['processed_at']
                )
                papers.append(paper)
            
            return papers
            
        except Exception as e:
            logger.error(f"Error listing papers: {str(e)}")
            return []
    
    async def get_paper(self, paper_id: int) -> Optional[PaperInfo]:
        """Get a specific paper by ID."""
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT id, title, authors, year, doi, abstract,
                           file_path, file_size, page_count, status,
                           chunk_count, embedding_count, uploaded_at, processed_at
                    FROM papers
                    WHERE id = $1
                    """,
                    paper_id
                )
            
            if not row:
                return None
            
            paper = PaperInfo(
                id=row['id'],
                title=row['title'],
                authors=row['authors'] or [],
                year=row['year'],
                doi=row['doi'],
                abstract=row['abstract'],
                file_path=row['file_path'],
                file_size=row['file_size'],
                page_count=row['page_count'],
                status=PaperStatus(row['status']),
                chunk_count=row['chunk_count'],
                embedding_count=row['embedding_count'],
                uploaded_at=row['uploaded_at'],
                processed_at=row['processed_at']
            )
            
            return paper
            
        except Exception as e:
            logger.error(f"Error getting paper {paper_id}: {str(e)}")
            return None
    
    async def delete_paper(self, paper_id: int) -> bool:
        """Delete a paper and its associated data."""
        try:
            # Get paper info first
            paper = await self.get_paper(paper_id)
            if not paper:
                return False
            
            # Delete from vector database
            await self.qdrant_service.delete_paper_embeddings(paper_id)
            
            # Delete file from disk
            if os.path.exists(paper.file_path):
                os.remove(paper.file_path)
            
            # Delete from database
            pool = get_postgres_pool()
            async with pool.acquire() as conn:
                await conn.execute("DELETE FROM papers WHERE id = $1", paper_id)
            
            logger.info(f"Successfully deleted paper {paper_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting paper {paper_id}: {str(e)}")
            return False
    
    async def get_paper_stats(self, paper_id: int) -> Optional[PaperStats]:
        """Get statistics for a specific paper."""
        try:
            pool = get_postgres_pool()
            
            async with pool.acquire() as conn:
                # Get query statistics
                stats_row = await conn.fetchrow(
                    """
                    SELECT 
                        COUNT(*) as total_queries,
                        AVG(confidence) as avg_confidence
                    FROM queries
                    WHERE $1 = ANY(papers_referenced)
                    """,
                    paper_id
                )
                
                # Get last queried timestamp
                last_queried = await conn.fetchval(
                    """
                    SELECT MAX(created_at)
                    FROM queries
                    WHERE $1 = ANY(papers_referenced)
                    """,
                    paper_id
                )
            
            total_queries = stats_row['total_queries'] or 0
            avg_confidence = float(stats_row['avg_confidence']) if stats_row['avg_confidence'] else 0.0
            
            stats = PaperStats(
                paper_id=paper_id,
                total_queries=total_queries,
                avg_relevance_score=avg_confidence,
                most_common_topics=[],  # Could be enhanced with NLP analysis
                last_queried=last_queried
            )
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting paper stats {paper_id}: {str(e)}")
            return None
    
    async def reprocess_paper(self, paper_id: int) -> bool:
        """Reprocess a paper (re-extract and re-embed)."""
        try:
            paper = await self.get_paper(paper_id)
            if not paper:
                return False
            
            # Delete existing embeddings
            await self.qdrant_service.delete_paper_embeddings(paper_id)
            
            # Update status to processing
            pool = get_postgres_pool()
            async with pool.acquire() as conn:
                await conn.execute(
                    "UPDATE papers SET status = $1 WHERE id = $2",
                    PaperStatus.PROCESSING.value, paper_id
                )
            
            # Re-extract text
            text_content, _ = await self.pdf_processor.extract_text_and_metadata(paper.file_path)
            
            # Re-process
            await self._process_paper(paper_id, text_content, paper.title)
            
            logger.info(f"Successfully reprocessed paper {paper_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error reprocessing paper {paper_id}: {str(e)}")
            return False
