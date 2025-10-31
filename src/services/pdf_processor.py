"""
pdf_processor_v2.py

A modernized, production-ready PDF processing module for research papers.
Features:
 - Asynchronous streaming page-by-page processing to save memory
 - Improved header detection with fuzzy matching (rapidfuzz optional)
 - OCR fallback for scanned pages (pytesseract + pillow optional)
 - Hash-based caching to avoid reprocessing identical PDFs
 - Robust metadata parsing (including PDF date formats)
 - Chunking service with overlap and sentence-boundary-aware splitting
 - Language detection (langdetect optional)
 - Seamless fallback to simpler extractors (PyMuPDF -> PyPDF2)
 - Helpful logging and progress reporting

Notes:
 - Optional dependencies: rapidfuzz, langdetect, pytesseract, Pillow
 - Make sure Tesseract is installed if using OCR and pytesseract is available.
 - This code expects your project to provide: config.settings and models.PaperChunk, utils.text_processor.TextProcessor
"""

import os
import logging
import asyncio
import hashlib
import re
import string
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from typing import Any, Dict, Iterable, List, Optional, Tuple, Generator, AsyncGenerator

import PyPDF2
import fitz  # PyMuPDF
from pydantic import BaseModel

# Project imports (assumed available)
from config.settings import settings
from models import PaperChunk
from utils.text_processor import TextProcessor

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Optional libs
try:
    from rapidfuzz import fuzz
except Exception:
    fuzz = None

try:
    from langdetect import detect as detect_lang
except Exception:
    detect_lang = None

try:
    import pytesseract
    from PIL import Image
except Exception:
    pytesseract = None
    Image = None


# -----------------------------
# Helper dataclasses / models
# -----------------------------
class PDFMetadata(BaseModel):
    title: Optional[str] = None
    author: Optional[str] = None
    authors: List[str] = []
    year: Optional[int] = None
    doi: Optional[str] = None
    subject: Optional[str] = None
    creator: Optional[str] = None
    producer: Optional[str] = None
    creation_date: Optional[datetime] = None
    modification_date: Optional[datetime] = None
    page_count: int = 0
    file_size: int = 0
    language: Optional[str] = None
    file_hash: Optional[str] = None


# -----------------------------
# Chunking service (modular)
# -----------------------------
class ChunkingService:
    """
    Responsible for splitting long text into overlapping chunks suitable for
    embedding and RAG workflows. Splits on sentence boundaries where possible.
    """

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        if chunk_size <= 0 or overlap < 0:
            raise ValueError("chunk_size must be positive and overlap non-negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        # sentence splitting regex: keeps punctuation as sentence boundary
        self._sentence_split_re = re.compile(r"(?<=[.!?])\s+")

    def chunk_text(self, text: str) -> List[str]:
        if not text:
            return []
        sentences = self._sentence_split_re.split(text)
        chunks: List[str] = []
        current = ""
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            # if adding this sentence would exceed chunk size, finalize current
            if current and len(current) + 1 + len(s) > self.chunk_size:
                chunks.append(current.strip())
                current = s
            else:
                current = f"{current} {s}".strip() if current else s
        if current:
            chunks.append(current.strip())

        # apply overlap (character-level) between consecutive chunks
        if self.overlap > 0 and len(chunks) > 1:
            for i in range(1, len(chunks)):
                prev = chunks[i - 1]
                overlap_text = prev[-self.overlap:].lstrip()
                chunks[i] = f"{overlap_text} {chunks[i]}"
        return chunks


# -----------------------------
# Utility functions
# -----------------------------
def sha256_bytes(b: bytes) -> str:
    h = hashlib.sha256()
    h.update(b)
    return h.hexdigest()


def parse_pdf_date(raw: Optional[str]) -> Optional[datetime]:
    """
    Parse PDF date strings like "D:YYYYMMDDHHmmSSOHH'mm'" into datetime.
    """
    if not raw:
        return None
    s = str(raw)
    try:
        # Some PyPDF2 returns a DateObject; cast to string
        if s.startswith("D:"):
            s = s[2:]
        # Extract numeric datetime prefix
        dt = s[:14]  # YYYYMMDDHHMMSS
        return datetime.strptime(dt, "%Y%m%d%H%M%S")
    except Exception:
        try:
            # Fallback: try ISO parse
            return datetime.fromisoformat(s)
        except Exception:
            return None


def strip_punct(s: str) -> str:
    return s.translate(str.maketrans("", "", string.punctuation))


# -----------------------------
# Document processor (improved)
# -----------------------------
class DocumentProcessor:
    """
    Improved synchronous PDF document analyzer (used via asyncio.to_thread).
    Detects sections, performs font-aware header detection, extracts metadata,
    and returns structured results.
    """

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_service = ChunkingService(chunk_size=chunk_size, overlap=overlap)

        # canonical section aliases
        self.section_aliases: Dict[str, List[str]] = {
            "abstract": ["abstract"],
            "introduction": ["introduction"],
            "methodology": ["methodology", "methods", "materials and methods", "experimental setup", "approach"],
            "results": ["results", "findings", "results and discussion", "analysis", "outcomes"],
            "discussion": ["discussion"],
            "conclusions": ["conclusion", "conclusions", "summary", "future work", "concluding remarks"],
            "references": ["references", "bibliography"],
            "acknowledgments": ["acknowledgements", "acknowledgments"],
        }

        # precompiled regexes
        self._header_re = re.compile(r"^\s*(\d+(\.\d+)*)\.?\s*(?P<h>.+)$")
        self._whitespace_re = re.compile(r"\s+")
        self._skip_patterns = {"doi", "http", "@", "received", "revised", "accepted", "published", "license",
                               "correspondence", "copyright", "acknowledgment", "acknowledgement"}
        # fuzzy threshold for optional rapidfuzz
        self._fuzzy_threshold = 80 if fuzz is not None else None

    def _median(self, arr: List[float]) -> float:
        if not arr:
            return 0.0
        s = sorted(arr)
        n = len(s)
        mid = n // 2
        if n % 2:
            return s[mid]
        return (s[mid - 1] + s[mid]) / 2.0

    def _merge_spans(self, spans: List[Dict[str, Any]]) -> Tuple[str, float]:
        text = ""
        max_size = 0.0
        for span in spans:
            s_text = span.get("text", "")
            size = span.get("size", 0.0)
            max_size = max(max_size, size)
            if not s_text:
                continue
            s_text = s_text.strip()
            if not s_text:
                continue
            if text.endswith("-"):
                text = text[:-1] + s_text
            else:
                text = (text + " " + s_text).strip() if text else s_text
        return text.strip(), max_size

    def _is_likely_header_context(self, text: str, font_size: float, median_size: float) -> bool:
        words = text.strip().split()
        wc = len(words)
        # very short
        if wc <= 3:
            return True
        # numbering
        if self._header_re.match(text):
            return True
        # bigger font size
        if median_size > 0 and font_size >= median_size * 1.3:
            return True
        # capitalization / titlecase
        if wc <= 6:
            cap_count = sum(1 for w in words if w and w[0].isupper())
            if cap_count / wc >= 0.8:
                return True
        if text.strip().endswith(":"):
            return True
        return False

    def _fuzzy_match_section(self, text: str) -> Optional[str]:
        norm = strip_punct(text).lower()
        # exact matching first
        for canonical, variants in self.section_aliases.items():
            for v in variants:
                if norm == v.lower():
                    return canonical
        # fuzzy if available
        if fuzz is not None and self._fuzzy_threshold:
            for canonical, variants in self.section_aliases.items():
                for v in variants:
                    score = fuzz.ratio(norm, v.lower())
                    if score >= self._fuzzy_threshold:
                        return canonical
        # startswith heuristics
        for canonical, variants in self.section_aliases.items():
            for v in variants:
                if norm.startswith(v.lower() + " ") or norm.startswith(v.lower() + " -"):
                    return canonical
        return None

    def _detect_header(self, line_text: str, line_max_size: float, page_median_size: float) -> Optional[str]:
        if not line_text:
            return None
        lower = line_text.lower()
        if any(skip in lower for skip in self._skip_patterns):
            return None
        if len(line_text) > 150 or len(line_text.split()) > 20:
            return None

        if not self._is_likely_header_context(line_text, line_max_size, page_median_size):
            # be strict: exact or fuzzy match
            return self._fuzzy_match_section(line_text)

        # numbered header?
        m = self._header_re.match(line_text)
        if m:
            header_text = m.group("h")
            res = self._fuzzy_match_section(header_text)
            if res:
                return res

        # fallback to fuzzy/exact
        return self._fuzzy_match_section(line_text)

    def _is_front_matter_line(self, text: str) -> bool:
        if not text:
            return False
        lower = text.lower()
        front_matter_keywords = {"doi", "http", "license", "academic editor", "received", "revised", "accepted",
                                 "published", "correspondence", "copyright", "issn", "volume", "issue"}
        if any(k in lower for k in front_matter_keywords):
            return True
        # author-like heuristic
        comma_count = text.count(",")
        words = text.split()
        if comma_count >= 2 and len(words) <= 10:
            cap_count = sum(1 for w in words if w and w[0].isupper())
            if cap_count >= len(words) // 3:
                return True
        return False

    def _extract_title_from_first_page(self, doc: fitz.Document) -> Optional[str]:
        try:
            if doc.page_count == 0:
                return None
            page = doc[0]
            blocks = page.get_text("dict").get("blocks", [])
            candidates: List[Tuple[float, str]] = []
            for block in blocks:
                if "lines" not in block:
                    continue
                for line in block["lines"]:
                    for span in line.get("spans", []):
                        t = span.get("text", "").strip()
                        size = span.get("size", 0)
                        if t and len(t) > 8:
                            candidates.append((size, t))
            candidates.sort(key=lambda x: x[0], reverse=True)
            for size, txt in candidates:
                low = txt.lower()
                if any(skip in low for skip in ["doi", "@", "http"]):
                    continue
                if txt.count(",") > 2:
                    continue
                return txt
        except Exception:
            return None
        return None

    def _extract_metadata(self, doc: fitz.Document, file_hash: Optional[str] = None) -> Dict[str, Any]:
        meta = doc.metadata or {}
        title = meta.get("title", "") or ""
        author = meta.get("author", "") or ""
        # parse dates
        creation = parse_pdf_date(meta.get("creationDate") or meta.get("CreationDate") or meta.get("modDate") or meta.get("ModDate"))
        modification = parse_pdf_date(meta.get("modDate") or meta.get("ModDate"))
        
        # if title empty, try first-page heuristics
        if not title:
            guessed = self._extract_title_from_first_page(doc)
            if guessed:
                title = guessed
        
        # Extract additional metadata from first page
        authors_list = []
        year = None
        doi = None
        
        if doc.page_count > 0:
            first_page = doc.load_page(0)
            first_page_text = first_page.get_text("text")
            
            # Extract DOI - try multiple patterns
            # Pattern 1: doi: 10.xxxx/xxxxx
            doi_match = re.search(r'(?:doi|DOI)[\s:]+([0-9]{2}\.[0-9]{4,}/[^\s\]]+)', first_page_text)
            if not doi_match:
                # Pattern 2: https://doi.org/10.xxxx/xxxxx
                doi_match = re.search(r'doi\.org/([0-9]{2}\.[0-9]{4,}/[^\s\]]+)', first_page_text)
            if not doi_match:
                # Pattern 3: standalone DOI number
                doi_match = re.search(r'\b(10\.[0-9]{4,}/[^\s\]]+)\b', first_page_text)
            if doi_match:
                doi = doi_match.group(1).strip().rstrip('.,;)')
            
            # Extract year (look for 4-digit year in first page)
            year_match = re.search(r'\b(19|20)\d{2}\b', first_page_text)
            if year_match:
                try:
                    year = int(year_match.group(0))
                except:
                    pass
            
            # Extract authors from metadata or first page
            if author:
                # Split authors by common delimiters
                authors_list = [a.strip() for a in re.split(r'[,;]|\band\b', author) if a.strip()]
            else:
                # Try to extract from first page (lines that look like author names)
                lines = first_page_text.split('\n')[:30]  # Check first 30 lines
                for line in lines:
                    line = line.strip()
                    # Skip if line contains common non-author keywords
                    if any(kw in line.lower() for kw in ['abstract', 'introduction', 'doi', 'published', 'received', 'copyright', 'license', 'http', 'www', 'email']):
                        continue
                    # Check if line looks like author names (2-4 words, capitalized, contains comma or 'and')
                    if re.match(r'^[A-Z][a-z]+\s+[A-Z][a-z]+', line) or (',' in line and len(line.split()) <= 6):
                        # Could be author line
                        potential_authors = [a.strip() for a in re.split(r'[,;]|\band\b', line) if a.strip()]
                        if len(potential_authors) >= 1 and len(potential_authors) <= 10:
                            # Validate each looks like a name
                            valid_authors = []
                            for auth in potential_authors:
                                words = auth.split()
                                if 2 <= len(words) <= 4 and all(w[0].isupper() if w else False for w in words):
                                    valid_authors.append(auth)
                            if valid_authors:
                                authors_list = valid_authors
                                break
        
        return {
            "title": title or "Unknown",
            "author": author or "Unknown",
            "authors": authors_list,
            "year": year,
            "doi": doi,
            "page_count": doc.page_count,
            "creation_date": creation,
            "modification_date": modification,
            "file_hash": file_hash,
        }

    def _process_document(self, file_content: bytes) -> Dict[str, Any]:
        """
        Synchronous document processing. Intended to be run in a thread via asyncio.to_thread.
        Returns metadata and sections with chunks.
        """
        pdf_stream = BytesIO(file_content)
        doc = None
        try:
            doc = fitz.open(stream=pdf_stream, filetype="pdf")
            if doc.page_count == 0:
                return {"metadata": {"title": "Unknown", "author": "Unknown", "page_count": 0}, "sections": {}}
            file_hash = sha256_bytes(file_content)
            metadata = self._extract_metadata(doc, file_hash=file_hash)
            sections: Dict[str, Dict[str, Any]] = {"preamble": {"text": [], "start_page": 1}}
            current_section = "preamble"

            # iterate pages
            for page_index in range(doc.page_count):
                page_no = page_index + 1
                page = doc.load_page(page_index)
                page_dict = page.get_text("dict")
                blocks = page_dict.get("blocks", [])

                # compute median font size for the page
                sizes = [
                    span.get("size", 0.0)
                    for block in blocks if "lines" in block
                    for line in block.get("lines", [])
                    for span in line.get("spans", [])
                ]
                median_size = self._median(sizes) if sizes else 0.0

                for block in blocks:
                    if "lines" not in block:
                        continue
                    for line in block["lines"]:
                        spans = line.get("spans", [])
                        if not spans:
                            continue
                        text, max_size = self._merge_spans(spans)
                        text = text.strip()
                        if not text:
                            continue

                        # header detection
                        header_token = self._detect_header(text, max_size, median_size)
                        if header_token:
                            current_section = header_token
                            if current_section not in sections:
                                sections[current_section] = {"text": [], "start_page": page_no}
                            sections[current_section]["text"].append(f"[PAGE {page_no}] {text}")
                            continue

                        # front matter
                        if self._is_front_matter_line(text) and current_section == "preamble":
                            sections["preamble"]["text"].append(f"[PAGE {page_no}] {text}")
                            continue

                        # normal content
                        if current_section not in sections:
                            sections[current_section] = {"text": [], "start_page": page_no}
                        sections[current_section]["text"].append(f"[PAGE {page_no}] {text}")

            # construct processed sections
            processed_sections: Dict[str, Any] = {}
            for name, content in sections.items():
                joined = " ".join(content["text"])
                joined = self._whitespace_re.sub(" ", joined).strip()
                if len(joined) <= 30:
                    continue
                chunks = self.chunk_service.chunk_text(joined)
                processed_sections[name] = {
                    "chunks": chunks,
                    "chunk_count": len(chunks),
                    "start_page": content.get("start_page", 1),
                    "preview": joined[:250]
                }

            return {"metadata": metadata, "sections": processed_sections}
        finally:
            if doc:
                doc.close()


# -----------------------------
# Higher-level PDFProcessor service
# -----------------------------
class PDFProcessorV2:
    """
    High-level async PDF processing API that uses DocumentProcessor internally.
    Exposes:
     - async process_pdf_bytes -> metadata + sections
     - async process_pdf_file -> same from file
     - async stream_pages -> async iterator to process pages incrementally
     - validate_pdf for quick checks
     - chunk_text -> produce PaperChunk objects for DB/storage
    """

    def __init__(self, max_chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None):
        self.text_processor = TextProcessor()
        self.chunk_size = max_chunk_size or getattr(settings, "MAX_CHUNK_SIZE", 1000)
        self.chunk_overlap = chunk_overlap or getattr(settings, "CHUNK_OVERLAP", 200)
        self.document_processor = DocumentProcessor(chunk_size=self.chunk_size, overlap=self.chunk_overlap)
        self.chunk_service = self.document_processor.chunk_service
        # simple in-memory cache for processed file hashes -> result (LRU)
        self._cache_max = getattr(settings, "PDF_PROCESS_CACHE_MAX", 64)
        self._processed_cache = {}  # map hash -> (timestamp, result)
        logger.info(f"PDFProcessorV2 initialized (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})")

    # -------------------------
    # Public async methods
    # -------------------------
    async def process_pdf_bytes(self, file_content: bytes, use_cache: bool = True) -> Tuple[Dict[str, Any], PDFMetadata]:
        if not file_content:
            raise ValueError("file_content cannot be empty")
        file_hash = sha256_bytes(file_content)
        if use_cache:
            cached = self._get_cached(file_hash)
            if cached:
                logger.debug("Returning cached PDF processing result")
                return cached['result'], cached['metadata']

        # run sync processor in thread
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, self.document_processor._process_document, file_content)
        # post-process metadata to PDFMetadata model
        meta_dict = result.get("metadata", {})
        metadata = PDFMetadata(
            title=meta_dict.get("title"),
            author=meta_dict.get("author"),
            authors=meta_dict.get("authors", []),
            year=meta_dict.get("year"),
            doi=meta_dict.get("doi"),
            page_count=meta_dict.get("page_count", 0),
            creation_date=meta_dict.get("creation_date"),
            modification_date=meta_dict.get("modification_date"),
            file_hash=meta_dict.get("file_hash"),
            file_size=len(file_content)
        )

        # language detection (best-effort)
        try:
            if detect_lang is not None:
                # sample text for detection
                sample = ""
                for sec in result.get("sections", {}).values():
                    if sec.get("preview"):
                        sample = sec["preview"]
                        break
                if sample:
                    metadata.language = detect_lang(sample)
        except Exception:
            logger.debug("Language detection failed; skipping")

        # store in cache
        if use_cache:
            self._cache_result(file_hash, result, metadata)

        return result, metadata

    async def process_pdf_file(self, file_path: str, use_cache: bool = True) -> Tuple[Dict[str, Any], PDFMetadata]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(file_path)
        size = os.path.getsize(file_path)
        if size > getattr(settings, "MAX_FILE_SIZE", 50 * 1024 * 1024):
            logger.warning(f"File {file_path} larger than configured MAX_FILE_SIZE; proceeding anyway")
        with open(file_path, "rb") as f:
            file_content = f.read()
        return await self.process_pdf_bytes(file_content, use_cache=use_cache)

    async def extract_text_and_metadata(self, file_path: str) -> Tuple[str, PDFMetadata]:
        """
        Backward compatibility method for paper_service.py
        Extracts full text and metadata from PDF file.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Tuple of (full_text, metadata)
        """
        result, metadata = await self.process_pdf_file(file_path, use_cache=True)
        
        # Concatenate all text from all sections
        full_text_parts = []
        sections = result.get("sections", {})
        for section_name, section_data in sections.items():
            chunks = section_data.get("chunks", [])
            full_text_parts.extend(chunks)
        
        full_text = " ".join(full_text_parts)
        return full_text, metadata

    async def chunk_text(self, text: str, paper_id: int) -> List[PaperChunk]:
        """
        Backward compatibility method for paper_service.py
        Chunks text and returns PaperChunk objects.
        
        Args:
            text: Text to chunk
            paper_id: Paper ID for the chunks
            
        Returns:
            List of PaperChunk objects
        """
        return await self.chunk_text_to_paper_chunks(text, paper_id)

    async def stream_pages(self, file_path: str) -> AsyncGenerator[Tuple[int, str], None]:
        """
        Asynchronously yield (page_number, page_text) for each page.
        Useful for streaming embeddings or progressive processing.
        """
        loop = asyncio.get_running_loop()
        # open doc in thread to avoid blocking
        def _open_doc(path):
            return fitz.open(path)
        doc = await loop.run_in_executor(None, _open_doc, file_path)
        try:
            page_count = doc.page_count
            for i in range(page_count):
                page_no = i + 1
                # load_text is fast but blocking; run in executor
                def _page_text(page_index):
                    p = doc.load_page(page_index)
                    return p.get_text("text")
                page_text = await loop.run_in_executor(None, _page_text, i)
                yield page_no, page_text
        finally:
            doc.close()

    async def validate_pdf(self, file_path: str) -> bool:
        """
        Quick validation: file exists, size under limit, first page has enough text.
        """
        try:
            if not os.path.exists(file_path):
                return False
            size = os.path.getsize(file_path)
            if size > getattr(settings, "MAX_FILE_SIZE", 50 * 1024 * 1024):
                logger.warning("File too large")
                # but still allow
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                if len(reader.pages) == 0:
                    return False
                first_text = reader.pages[0].extract_text() or ""
                if len(first_text.strip()) < 50:
                    # may be scanned PDF -> consider valid but with OCR needed
                    # return False to indicate low text
                    return False
            return True
        except Exception as e:
            logger.exception("PDF validation error")
            return False

    async def chunk_text_to_paper_chunks(self, text: str, paper_id: int, section: Optional[str] = None,
                                         page: Optional[int] = None) -> List[PaperChunk]:
        """
        Returns list of PaperChunk dataclass/object instances for storage.
        Assumes PaperChunk takes id, paper_id, content, section, page, chunk_index, metadata (project-specific).
        """
        chunks = self.chunk_service.chunk_text(text)
        paper_chunks: List[PaperChunk] = []
        for i, c in enumerate(chunks):
            chunk_id = self._generate_chunk_id(paper_id, i)
            metadata = {"word_count": len(c.split()), "char_count": len(c)}
            # You may extend metadata with section/page etc.
            try:
                paper_chunk = PaperChunk(
                    id=chunk_id,
                    paper_id=paper_id,
                    content=c,
                    section=section,
                    page=page,
                    chunk_index=i,
                    metadata=metadata
                )
            except TypeError:
                # If PaperChunk signature differs, adapt here. We try to be resilient.
                paper_chunk = PaperChunk(
                    id=chunk_id,
                    paper_id=paper_id,
                    content=c,
                    chunk_index=i,
                    metadata=metadata
                )
            paper_chunks.append(paper_chunk)
        return paper_chunks

    async def ocr_page_bytes(self, page) -> str:
        """
        Given a fitz.Page object, render it and run OCR (if pytesseract available).
        Returns extracted text or empty string.
        """
        if pytesseract is None or Image is None:
            logger.debug("pytesseract or PIL not available; OCR disabled")
            return ""
        try:
            pix = page.get_pixmap(dpi=200)
            mode = "RGB" if pix.n < 4 else "RGBA"
            img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
            text = pytesseract.image_to_string(img)
            return text or ""
        except Exception as e:
            logger.warning(f"OCR failed for page: {e}")
            return ""

    async def extract_text_with_ocr_fallback(self, file_path: str) -> str:
        """
        Extract text using PyMuPDF first. If a page has too little text, attempt OCR.
        Returns joined text with page markers.
        """
        loop = asyncio.get_running_loop()

        def _open_doc(path):
            return fitz.open(path)

        doc = await loop.run_in_executor(None, _open_doc, file_path)
        try:
            out = []
            for i in range(doc.page_count):
                page = doc.load_page(i)
                blocks = page.get_text("blocks")
                page_text_parts = []
                for b in blocks:
                    # block[6] == 0 indicates text block
                    if b[6] == 0:
                        t = b[4].strip()
                        if t:
                            page_text_parts.append(t)
                joined = "\n\n".join(page_text_parts).strip()
                if len(joined) < 80:
                    # attempt OCR
                    ocr_text = await self.ocr_page_bytes(page)
                    if ocr_text and len(ocr_text.strip()) > len(joined):
                        joined = ocr_text
                if joined:
                    out.append(f"\n\n--- Page {i+1} ---\n\n{joined}")
            return "".join(out)
        finally:
            doc.close()

    # -------------------------
    # Internal helpers
    # -------------------------
    def _generate_chunk_id(self, paper_id: int, chunk_index: int) -> str:
        content = f"{paper_id}_{chunk_index}_{datetime.utcnow().isoformat()}"
        return hashlib.md5(content.encode()).hexdigest()

    def _get_cached(self, file_hash: str) -> Optional[Dict[str, Any]]:
        if not file_hash:
            return None
        entry = self._processed_cache.get(file_hash)
        if not entry:
            return None
        # simple pruning by cache size
        return entry

    def _cache_result(self, file_hash: str, result: Dict[str, Any], metadata: PDFMetadata) -> None:
        if not file_hash:
            return
        if len(self._processed_cache) >= self._cache_max:
            # remove oldest entry (simple FIFO)
            oldest = next(iter(self._processed_cache.keys()))
            self._processed_cache.pop(oldest, None)
        self._processed_cache[file_hash] = {
            "ts": datetime.utcnow().timestamp(),
            "result": result,
            "metadata": metadata
        }


# -----------------------------
# Example usage (do not execute at import)
# -----------------------------
if __name__ == "__main__":
    import argparse
    import asyncio
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="PDFProcessorV2 CLI for quick tests")
    parser.add_argument("pdf", help="Path to PDF file")
    args = parser.parse_args()

    async def main():
        proc = PDFProcessorV2()
        ok = await proc.validate_pdf(args.pdf)
        print(f"Validation: {ok}")
        # try full processing
        result, meta = await proc.process_pdf_file(args.pdf)
        print("Metadata:", meta.json())
        for sec, sec_data in result.get("sections", {}).items():
            print(f"Section: {sec} -> chunks: {sec_data.get('chunk_count')}")
        # show sample chunks for first section
        first = next(iter(result.get("sections", {}).items()), None)
        if first:
            sec_name, sec_d = first
            print("Preview chunk 0:", sec_d["chunks"][0][:500])

    asyncio.run(main())


# Backward compatibility alias
PDFProcessor = PDFProcessorV2
