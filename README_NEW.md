# 🎓 Research Paper RAG System - Production Ready

A production-ready RAG (Retrieval-Augmented Generation) system that helps researchers efficiently query and understand academic papers using intelligent document processing, semantic search, and AI-powered answer generation.

---

## 📑 Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [System Architecture](#system-architecture)
- [Quick Start](#quick-start)
- [API Documentation](#api-documentation)
- [Configuration](#configuration)
- [Example Usage](#example-usage)
- [Development](#development)
- [Testing](#testing)

---

## ✨ Features

### Core Functionality
- **📄 PDF Processing**: Extract text from research papers with section awareness
- **🔍 Semantic Search**: Find relevant information using vector similarity
- **🤖 AI-Powered Answers**: Generate accurate answers with citations
- **📊 Analytics**: Track queries, popular topics, and system performance
- **🗂️ Paper Management**: Upload, view, delete papers and their metadata

### Advanced Features
- **Multi-LLM Support**: DeepSeek, Gemini, OpenAI, Ollama
- **Intelligent Chunking**: Preserve semantic context across text segments
- **Citation Tracking**: Include source references with relevance scores
- **Query History**: Track and analyze user queries
- **Error Handling**: Comprehensive error handling and logging

---

## 🛠️ Tech Stack

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| **Backend** | FastAPI | 0.104.1 | High-performance async API framework |
| **Database** | PostgreSQL | 15 | Metadata and query storage |
| **Vector DB** | Qdrant | 1.7.0 | Vector similarity search |
| **Embeddings** | sentence-transformers | 3.3.0 | Text vectorization (all-MiniLM-L6-v2) |
| **LLM** | DeepSeek/Gemini | Latest | Answer generation |
| **PDF Processing** | PyMuPDF + PyPDF2 | 1.23.8 / 3.0.1 | PDF text extraction |
| **Python** | 3.12+ | - | Programming language |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Client/User                           │
└────────────────────┬────────────────────────────────────────┘
                     │ HTTP/REST
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Application                       │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  API Layer (endpoints.py, papers.py, queries.py)     │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Service Layer (business logic)                      │   │
│  │  • pdf_processor.py    - Extract & chunk PDFs        │   │
│  │  • embedding_service.py - Generate vectors           │   │
│  │  • rag_service.py      - RAG pipeline                │   │
│  │  • llm_service.py      - LLM integration             │   │
│  │  • paper_service.py    - Paper management            │   │
│  │  • query_service.py    - Query tracking              │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Database Layer (connection.py)                      │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────┬──────────────────────┬─────────────────────┬──────┘
          │                      │                     │
          ▼                      ▼                     ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  PostgreSQL     │  │    Qdrant       │  │  DeepSeek API   │
│  (Metadata)     │  │  (Vectors)      │  │     (LLM)       │
│  • Papers       │  │  • Embeddings   │  │  • Answers      │
│  • Queries      │  │  • Search       │  │  • Generation   │
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

### Data Flow

1. **Document Ingestion**:
   ```
   PDF Upload → Extract Text → Chunk Text → Generate Embeddings → 
   Store in Qdrant → Save Metadata in PostgreSQL
   ```

2. **Query Processing**:
   ```
   User Question → Generate Query Embedding → Vector Search in Qdrant → 
   Retrieve Context → LLM Answer Generation → Return with Citations
   ```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.12+**
- **Docker & Docker Compose**
- **Git**

### Installation Steps

#### 1. Clone the Repository
```bash
git clone https://github.com/md-abdullah-92/research-paper-rag-assessment.git
cd research-paper-rag-assessment
```

#### 2. Set Up Environment
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### 3. Configure Environment Variables
```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
nano .env  # or use your preferred editor
```

**Required Configuration:**
```bash
# Database
DATABASE_URL=postgresql://username:password@localhost:5433/research_rag

# Qdrant
QDRANT_HOST=localhost
QDRANT_PORT=6333

# LLM Provider (choose one)
LLM_PROVIDER=deepseek  # Options: deepseek, gemini, openai, ollama
DEEPSEEK_API_KEY=your-api-key-here
```

#### 4. Start Database Services
```bash
# Start PostgreSQL and Qdrant using Docker Compose
docker-compose up -d

# Verify services are running
docker-compose ps
```

#### 5. Initialize Database
```bash
# Run database initialization
python src/init_db.py
```

#### 6. Start the Application
```bash
# Start the FastAPI server
python src/main.py

# Or with uvicorn directly
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

#### 7. Verify Installation
```bash
# Check API health
curl http://localhost:8000/health

# View API documentation
open http://localhost:8000/docs
```

### Quick Test
```bash
# Upload a sample paper
curl -X POST http://localhost:8000/api/papers/upload \
  -F "file=@sample_papers/paper_1.pdf"

# Query the system
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is blockchain sustainability?",
    "top_k": 5
  }'
```

---

## 📚 API Documentation

### Base URL
```
http://localhost:8000
```

### Interactive Documentation
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Endpoints

#### 1. Paper Management

##### Upload Paper
```http
POST /api/papers/upload
Content-Type: multipart/form-data

Parameters:
  file: PDF file (max 50MB)
  
Response: 200 OK
{
  "id": 1,
  "title": "Blockchain Sustainability Research",
  "authors": ["John Doe", "Jane Smith"],
  "year": 2023,
  "file_path": "uploads/paper.pdf",
  "status": "completed",
  "chunk_count": 45,
  "uploaded_at": "2025-10-31T12:00:00"
}
```

##### List All Papers
```http
GET /api/papers

Response: 200 OK
[
  {
    "id": 1,
    "title": "Paper Title",
    "authors": ["Author 1"],
    "year": 2023,
    "page_count": 12,
    "chunk_count": 45
  }
]
```

##### Get Paper Details
```http
GET /api/papers/{paper_id}

Response: 200 OK
{
  "id": 1,
  "title": "Paper Title",
  "authors": ["Author 1", "Author 2"],
  "year": 2023,
  "doi": "10.1000/example",
  "abstract": "Paper abstract...",
  "file_size": 2048576,
  "page_count": 12
}
```

##### Delete Paper
```http
DELETE /api/papers/{paper_id}

Response: 200 OK
{
  "message": "Paper 1 deleted successfully"
}
```

##### Get Paper Statistics
```http
GET /api/papers/{paper_id}/stats

Response: 200 OK
{
  "paper_id": 1,
  "query_count": 42,
  "avg_relevance": 0.85,
  "most_queried_topics": ["methodology", "results"]
}
```

#### 2. Query System

##### Query Papers (Main Endpoint)
```http
POST /api/query
Content-Type: application/json

{
  "question": "What methodology was used in the transformer paper?",
  "top_k": 5,
  "paper_ids": [1, 3],  // optional: limit to specific papers
  "confidence_threshold": 0.3
}

Response: 200 OK
{
  "query_id": 12345,
  "answer": "The transformer paper uses a self-attention mechanism...",
  "citations": [
    {
      "paper_title": "Attention is All You Need",
      "paper_id": 3,
      "section": "Methodology",
      "page": 3,
      "relevance_score": 0.89,
      "text_snippet": "We propose a new simple network..."
    }
  ],
  "sources_used": ["paper_3.pdf"],
  "confidence": 0.85,
  "response_time_ms": 1250
}
```

##### Get Query History
```http
GET /api/queries/history?skip=0&limit=50

Response: 200 OK
[
  {
    "id": 1,
    "question": "What is blockchain?",
    "answer": "Blockchain is...",
    "confidence": 0.92,
    "created_at": "2025-10-31T12:00:00"
  }
]
```

#### 3. Analytics

##### Get Popular Topics
```http
GET /api/analytics/popular?limit=10

Response: 200 OK
[
  {
    "topic": "blockchain",
    "count": 42,
    "avg_confidence": 0.87
  },
  {
    "topic": "machine learning",
    "count": 35,
    "avg_confidence": 0.91
  }
]
```

##### Get System Analytics
```http
GET /api/analytics

Response: 200 OK
{
  "total_papers": 13,
  "total_queries": 156,
  "avg_response_time_ms": 1340,
  "avg_confidence": 0.82,
  "popular_topics": ["blockchain", "AI", "sustainability"]
}
```

---

## ⚙️ Configuration

### Environment Variables

Create a `.env` file with the following variables:

```bash
# Application
DEBUG=false
HOST=0.0.0.0
PORT=8000

# Security
SECRET_KEY=your-super-secret-key-change-in-production

# Database - PostgreSQL
DATABASE_URL=postgresql://username:password@localhost:5433/research_rag
DATABASE_NAME=research_rag

# Qdrant Vector Database
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION_NAME=research_papers

# LLM Configuration
LLM_PROVIDER=deepseek  # Options: ollama, deepseek, openai, gemini
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
DEEPSEEK_API_KEY=your-deepseek-api-key
DEEPSEEK_MODEL=deepseek-chat
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-3.5-turbo
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-2.5-flash

# Embedding Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# RAG Configuration
MAX_CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K_RETRIEVAL=5
RETRIEVAL_THRESHOLD=0.7

# File Upload
MAX_FILE_SIZE=50000000  # 50MB
UPLOAD_DIR=uploads

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/app.log
```

### Docker Compose Configuration

The `docker-compose.yml` sets up PostgreSQL and Qdrant:

```yaml
version: '3.8'

services:
  postgres:
    image: postgres:15-alpine
    environment:
      POSTGRES_USER: username
      POSTGRES_PASSWORD: password
      POSTGRES_DB: research_rag
    ports:
      - "5433:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data

  qdrant:
    image: qdrant/qdrant:v1.7.0
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  postgres_data:
  qdrant_data:
```

---

## 💡 Example Usage

### Complete Workflow Example

```bash
# 1. Start services
docker-compose up -d

# 2. Upload research papers
for paper in sample_papers/*.pdf; do
  curl -X POST http://localhost:8000/api/papers/upload \
    -F "file=@$paper"
  sleep 2
done

# 3. List uploaded papers
curl http://localhost:8000/api/papers | jq

# 4. Query the system
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main challenges in blockchain sustainability?",
    "top_k": 5
  }' | jq

# 5. Query specific papers only
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What methodology was used?",
    "top_k": 3,
    "paper_ids": [1, 2, 3]
  }' | jq

# 6. View query history
curl http://localhost:8000/api/queries/history | jq

# 7. Get popular topics
curl http://localhost:8000/api/analytics/popular | jq

# 8. Get paper statistics
curl http://localhost:8000/api/papers/1/stats | jq

# 9. Delete a paper
curl -X DELETE http://localhost:8000/api/papers/1
```

### Python Client Example

```python
import requests

BASE_URL = "http://localhost:8000"

# Upload a paper
with open("paper.pdf", "rb") as f:
    response = requests.post(
        f"{BASE_URL}/api/papers/upload",
        files={"file": f}
    )
    paper = response.json()
    print(f"Uploaded: {paper['title']}")

# Query the system
query_response = requests.post(
    f"{BASE_URL}/api/query",
    json={
        "question": "What is blockchain sustainability?",
        "top_k": 5
    }
)
result = query_response.json()
print(f"Answer: {result['answer']}")
print(f"Citations: {len(result['citations'])}")

# View all papers
papers = requests.get(f"{BASE_URL}/api/papers").json()
for paper in papers:
    print(f"- {paper['title']} ({paper['year']})")
```

---

## 🧪 Testing

### Run Tests
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_api.py

# Run with verbose output
pytest -v
```

### Manual Testing
```bash
# Test paper upload
./test_upload.sh

# Test complete system
./test_complete_system.sh
```

---

## 🔧 Development

### Project Structure
```
research-paper-rag-assessment/
├── src/
│   ├── main.py              # FastAPI application entry
│   ├── init_db.py           # Database initialization
│   ├── api/                 # API endpoints
│   ├── services/            # Business logic
│   ├── models/              # Data models
│   ├── database/            # Database connections
│   └── utils/               # Utilities
├── config/                  # Configuration
├── tests/                   # Unit tests
├── docs/                    # Documentation
├── sample_papers/           # Test PDFs
├── docker-compose.yml       # Docker services
├── requirements.txt         # Python dependencies
├── .env.example             # Environment template
└── README.md               # This file
```

### Adding New Features

1. **Add a new endpoint**: Create in `src/api/`
2. **Add business logic**: Create service in `src/services/`
3. **Add data model**: Update `src/models/__init__.py`
4. **Add tests**: Create test file in `tests/`

---

## 📝 Logging

Logs are stored in `logs/` directory:
- `logs/app.log` - Application logs
- `logs/server.log` - Server logs

View logs in real-time:
```bash
tail -f logs/server.log
```

---

## 🐛 Troubleshooting

### Common Issues

**1. Database Connection Error**
```bash
# Check if PostgreSQL is running
docker-compose ps
# Restart if needed
docker-compose restart postgres
```

**2. Qdrant Connection Error**
```bash
# Check Qdrant status
curl http://localhost:6333/collections
# Restart if needed
docker-compose restart qdrant
```

**3. LLM API Errors**
- Check API key in `.env`
- Verify API quota/credits
- Check internet connection

**4. PDF Processing Fails**
- Ensure PDF is not password-protected
- Check file size (max 50MB)
- Verify PDF is not corrupted

---

## 📄 License

This project is for assessment purposes.

---

## 🤝 Support

For questions or issues:
- Open an issue on GitHub
- Check the documentation in `docs/`
- Review API docs at http://localhost:8000/docs

---

**Built with ❤️ using FastAPI, Qdrant, and AI**
