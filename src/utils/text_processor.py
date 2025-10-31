"""
Text processing utilities for intelligent chunking and section identification.
"""

import re
import logging
from typing import List, Dict, Any
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

logger = logging.getLogger(__name__)


class TextProcessor:
    """Service for advanced text processing operations."""
    
    def __init__(self):
        self._ensure_nltk_data()
        self.stop_words = set(stopwords.words('english'))
    
    def _ensure_nltk_data(self):
        """Ensure required NLTK data is downloaded."""
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
        except LookupError:
            logger.info("Downloading required NLTK data...")
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
    
    async def create_semantic_chunks(
        self, 
        text: str, 
        max_size: int = 1000, 
        overlap: int = 200
    ) -> List[Dict[str, Any]]:
        """
        Create semantically meaningful chunks from text.
        
        Args:
            text: Input text to chunk
            max_size: Maximum chunk size in characters
            overlap: Overlap between chunks in characters
            
        Returns:
            List of chunk dictionaries with metadata
        """
        try:
            # First, identify sections
            sections = await self.identify_sections(text)
            
            chunks = []
            current_position = 0
            
            for section_name, section_text in sections.items():
                if not section_text.strip():
                    continue
                
                # Split section into sentences
                sentences = sent_tokenize(section_text)
                
                # Create chunks within the section
                section_chunks = self._create_section_chunks(
                    sentences, section_name, max_size, overlap, current_position
                )
                
                chunks.extend(section_chunks)
                current_position += len(section_text)
            
            # If no sections identified, chunk the entire text
            if not chunks:
                sentences = sent_tokenize(text)
                chunks = self._create_section_chunks(
                    sentences, "content", max_size, overlap, 0
                )
            
            logger.info(f"Created {len(chunks)} semantic chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error creating semantic chunks: {str(e)}")
            # Fallback to simple chunking
            return await self._simple_chunk(text, max_size, overlap)
    
    def _create_section_chunks(
        self, 
        sentences: List[str], 
        section_name: str, 
        max_size: int, 
        overlap: int,
        start_position: int
    ) -> List[Dict[str, Any]]:
        """Create chunks from sentences within a section."""
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence would exceed max_size, finalize current chunk
            if current_size + sentence_size > max_size and current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'section': section_name,
                    'type': 'content',
                    'word_count': len(word_tokenize(chunk_text)),
                    'sentence_count': len(current_chunk),
                    'start_position': start_position
                })
                
                # Handle overlap - keep last few sentences
                if overlap > 0:
                    overlap_sentences = []
                    overlap_size = 0
                    
                    for sent in reversed(current_chunk):
                        if overlap_size + len(sent) <= overlap:
                            overlap_sentences.insert(0, sent)
                            overlap_size += len(sent)
                        else:
                            break
                    
                    current_chunk = overlap_sentences
                    current_size = overlap_size
                else:
                    current_chunk = []
                    current_size = 0
            
            current_chunk.append(sentence)
            current_size += sentence_size
        
        # Add remaining sentences as final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'section': section_name,
                'type': 'content',
                'word_count': len(word_tokenize(chunk_text)),
                'sentence_count': len(current_chunk),
                'start_position': start_position
            })
        
        return chunks
    
    async def _simple_chunk(
        self, 
        text: str, 
        max_size: int, 
        overlap: int
    ) -> List[Dict[str, Any]]:
        """Simple character-based chunking as fallback."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + max_size
            
            # Try to break at word boundary
            if end < len(text):
                # Find last space within the chunk
                last_space = text.rfind(' ', start, end)
                if last_space != -1 and last_space > start:
                    end = last_space
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    'text': chunk_text,
                    'section': 'content',
                    'type': 'content',
                    'word_count': len(word_tokenize(chunk_text)),
                    'start_position': start
                })
            
            # Move start position considering overlap
            start = max(start + 1, end - overlap)
        
        return chunks
    
    async def identify_sections(
        self, 
        text: str, 
        section_patterns: List[str] = None
    ) -> Dict[str, str]:
        """
        Identify and extract sections from academic paper text.
        
        Args:
            text: Input text
            section_patterns: List of regex patterns for section headers
            
        Returns:
            Dictionary mapping section names to content
        """
        if section_patterns is None:
            section_patterns = [
                r'abstract',
                r'introduction',
                r'methodology|methods?',
                r'results?',
                r'discussion',
                r'conclusion',
                r'references?|bibliography',
                r'acknowledgments?'
            ]
        
        sections = {}
        
        try:
            # Split text into lines for processing
            lines = text.split('\n')
            current_section = 'introduction'  # Default section
            current_content = []
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Check if line is a section header
                section_found = None
                for pattern in section_patterns:
                    if re.match(rf'^{pattern}\.?\s*$', line.lower()):
                        section_found = pattern.split('|')[0]  # Use first part of pattern
                        break
                
                if section_found:
                    # Save previous section
                    if current_content:
                        sections[current_section] = '\n'.join(current_content)
                    
                    # Start new section
                    current_section = section_found
                    current_content = []
                else:
                    current_content.append(line)
            
            # Save final section
            if current_content:
                sections[current_section] = '\n'.join(current_content)
            
            # If no sections found, return entire text as content
            if not sections:
                sections['content'] = text
            
            return sections
            
        except Exception as e:
            logger.warning(f"Section identification failed: {str(e)}")
            return {'content': text}
    
    async def extract_keywords(self, text: str, max_keywords: int = 10) -> List[str]:
        """
        Extract important keywords from text.
        
        Args:
            text: Input text
            max_keywords: Maximum number of keywords to return
            
        Returns:
            List of important keywords
        """
        try:
            # Tokenize and clean text
            words = word_tokenize(text.lower())
            
            # Filter out stopwords and non-alphabetic words
            keywords = [
                word for word in words 
                if word.isalpha() and word not in self.stop_words and len(word) > 3
            ]
            
            # Count word frequencies
            word_freq = {}
            for word in keywords:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            # Sort by frequency and return top keywords
            sorted_keywords = sorted(
                word_freq.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            return [word for word, freq in sorted_keywords[:max_keywords]]
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            return []
    
    async def clean_text(self, text: str) -> str:
        """
        Clean and normalize text for better processing.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        try:
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text)
            
            # Remove special characters but keep punctuation
            text = re.sub(r'[^\w\s\.,;:!?()-]', '', text)
            
            # Fix common OCR errors
            text = text.replace('ﬁ', 'fi').replace('ﬂ', 'fl')
            
            # Normalize quotes
            text = text.replace('"', '"').replace('"', '"')
            text = text.replace(''', "'").replace(''', "'")
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error cleaning text: {str(e)}")
            return text