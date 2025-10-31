"""
Qdrant vector database service for storing and retrieving paper embeddings.
"""

import logging
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
import uuid

from config.settings import settings
from database.connection import get_qdrant_client
from models import PaperChunk

logger = logging.getLogger(__name__)


class QdrantService:
    """Service for interacting with Qdrant vector database."""
    
    def __init__(self):
        self.client: Optional[QdrantClient] = None
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Qdrant client."""
        try:
            self.client = get_qdrant_client()
            logger.info("Qdrant client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant client: {str(e)}")
            # Create a new client as fallback
            self.client = QdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT
            )
    
    async def store_embeddings(
        self,
        chunks: List[PaperChunk],
        embeddings: List[List[float]],
        paper_title: str
    ) -> bool:
        """
        Store paper chunks and their embeddings in Qdrant.
        
        Args:
            chunks: List of paper chunks
            embeddings: List of embeddings corresponding to chunks
            paper_title: Title of the paper
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not self.client:
                raise RuntimeError("Qdrant client not initialized")
            
            if len(chunks) != len(embeddings):
                raise ValueError("Number of chunks and embeddings must match")
            
            logger.info(f"Storing {len(chunks)} chunks for paper: {paper_title}")
            
            # Prepare points for Qdrant
            points = []
            for chunk, embedding in zip(chunks, embeddings):
                point_id = str(uuid.uuid4())
                
                payload = {
                    "paper_id": chunk.paper_id,
                    "paper_title": paper_title,
                    "content": chunk.content,
                    "section": chunk.section,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "metadata": chunk.metadata
                }
                
                point = models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
                points.append(point)
            
            # Upload points to Qdrant in batches
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch
                )
            
            logger.info(f"Successfully stored {len(points)} embeddings for paper {paper_title}")
            return True
            
        except Exception as e:
            logger.error(f"Error storing embeddings: {str(e)}")
            return False
    
    async def search_similar_chunks(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        paper_ids: Optional[List[int]] = None,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks in the vector database.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            paper_ids: Optional list of paper IDs to filter by
            threshold: Minimum similarity threshold
            
        Returns:
            List of similar chunks with metadata and scores
        """
        try:
            if not self.client:
                raise RuntimeError("Qdrant client not initialized")
            
            logger.info(f"Searching for top {top_k} similar chunks")
            
            # Prepare filter if paper_ids provided
            query_filter = None
            if paper_ids:
                query_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id",
                            match=models.MatchAny(any=paper_ids)
                        )
                    ]
                )
            
            # Search in Qdrant
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=query_filter,
                limit=top_k,
                score_threshold=threshold
            )
            
            # Format results
            results = []
            for scored_point in search_result:
                result = {
                    "id": scored_point.id,
                    "score": scored_point.score,
                    "paper_id": scored_point.payload.get("paper_id"),
                    "paper_title": scored_point.payload.get("paper_title"),
                    "content": scored_point.payload.get("content"),
                    "section": scored_point.payload.get("section"),
                    "page": scored_point.payload.get("page"),
                    "chunk_index": scored_point.payload.get("chunk_index"),
                    "metadata": scored_point.payload.get("metadata", {})
                }
                results.append(result)
            
            logger.info(f"Found {len(results)} similar chunks")
            return results
            
        except Exception as e:
            logger.error(f"Error searching similar chunks: {str(e)}")
            return []
    
    async def delete_paper_embeddings(self, paper_id: int) -> bool:
        """
        Delete all embeddings for a specific paper.
        
        Args:
            paper_id: ID of the paper to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not self.client:
                raise RuntimeError("Qdrant client not initialized")
            
            logger.info(f"Deleting embeddings for paper {paper_id}")
            
            # Delete points with matching paper_id
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="paper_id",
                                match=models.MatchValue(value=paper_id)
                            )
                        ]
                    )
                )
            )
            
            logger.info(f"Successfully deleted embeddings for paper {paper_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting embeddings for paper {paper_id}: {str(e)}")
            return False
    
    async def get_paper_chunk_count(self, paper_id: int) -> int:
        """
        Get the number of chunks stored for a paper.
        
        Args:
            paper_id: ID of the paper
            
        Returns:
            Number of chunks
        """
        try:
            if not self.client:
                raise RuntimeError("Qdrant client not initialized")
            
            # Count points with matching paper_id
            result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id",
                            match=models.MatchValue(value=paper_id)
                        )
                    ]
                ),
                limit=1,
                with_payload=False,
                with_vectors=False
            )
            
            # Get total count from collection info
            collection_info = self.client.get_collection(self.collection_name)
            
            # For more accurate count, we'd need to scroll through all results
            # This is a simplified version
            count_result = self.client.count(
                collection_name=self.collection_name,
                count_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id",
                            match=models.MatchValue(value=paper_id)
                        )
                    ]
                )
            )
            
            return count_result.count
            
        except Exception as e:
            logger.error(f"Error getting chunk count for paper {paper_id}: {str(e)}")
            return 0
    
    async def find_similar_papers(
        self,
        paper_id: int,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Find papers similar to a given paper.
        
        Args:
            paper_id: ID of the reference paper
            top_k: Number of similar papers to return
            
        Returns:
            List of similar papers with similarity scores
        """
        try:
            if not self.client:
                raise RuntimeError("Qdrant client not initialized")
            
            logger.info(f"Finding papers similar to paper {paper_id}")
            
            # Get chunks from the reference paper
            chunks = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id",
                            match=models.MatchValue(value=paper_id)
                        )
                    ]
                ),
                limit=10,  # Use first 10 chunks as reference
                with_vectors=True
            )
            
            if not chunks[0]:
                return []
            
            # Use the first chunk's vector to find similar papers
            reference_vector = chunks[0][0].vector
            
            # Search for similar vectors from different papers
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=reference_vector,
                query_filter=models.Filter(
                    must_not=[
                        models.FieldCondition(
                            key="paper_id",
                            match=models.MatchValue(value=paper_id)
                        )
                    ]
                ),
                limit=top_k * 3  # Get more to aggregate by paper
            )
            
            # Aggregate results by paper
            paper_scores = {}
            for result in search_results:
                pid = result.payload.get("paper_id")
                title = result.payload.get("paper_title")
                score = result.score
                
                if pid not in paper_scores:
                    paper_scores[pid] = {
                        "paper_id": pid,
                        "paper_title": title,
                        "avg_score": 0.0,
                        "scores": []
                    }
                
                paper_scores[pid]["scores"].append(score)
            
            # Calculate average scores
            similar_papers = []
            for paper_data in paper_scores.values():
                paper_data["avg_score"] = sum(paper_data["scores"]) / len(paper_data["scores"])
                del paper_data["scores"]
                similar_papers.append(paper_data)
            
            # Sort by average score and return top_k
            similar_papers.sort(key=lambda x: x["avg_score"], reverse=True)
            
            return similar_papers[:top_k]
            
        except Exception as e:
            logger.error(f"Error finding similar papers: {str(e)}")
            return []
    
    async def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            if not self.client:
                raise RuntimeError("Qdrant client not initialized")
            
            collection_info = self.client.get_collection(self.collection_name)
            
            return {
                "collection_name": self.collection_name,
                "vectors_count": collection_info.vectors_count,
                "points_count": collection_info.points_count,
                "status": collection_info.status,
                "config": {
                    "vector_size": collection_info.config.params.vectors.size,
                    "distance": collection_info.config.params.vectors.distance.name
                }
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {str(e)}")
            return {}
