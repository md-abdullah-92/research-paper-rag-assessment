# Research Paper RAG System - Setup Guide

## 📁 Project Structure

```
research-paper-rag-assessment/
├── 📁 src/                          # Main application code
│   ├── 📄 main.py                   # FastAPI application entry point
│   ├── 📄 __init__.py
│   ├── 📁 api/                      # API endpoints
│   │   ├── 📄 __init__.py
│   │   ├── 📄 routes.py             # Main router configuration
│   │   ├── 📄 papers.py             # Paper management endpoints
│   │   ├── 📄 queries.py            # Query processing endpoints
│   │   └── 📄 analytics.py          # Analytics endpoints
│   ├── 📁 models/                   # Pydantic data models
│   │   └── 📄 __init__.py           # All data models and schemas
│   ├── 📁 services/                 # Business logic layer
│   │   ├── 📄 __init__.py
│   │   ├── 📄 pdf_processor.py      # PDF text extraction and chunking
│   │   ├── 📄 embedding_service.py  # Text embedding generation
│   │   ├── 📄 rag_service.py        # Main RAG pipeline
│   │   ├── 📄 llm_service.py        # LLM integration (Ollama/DeepSeek)
│   │   ├── 📄 paper_service.py      # Paper management service
│   │   ├── 📄 query_service.py      # Query history and management
│   │   ├── 📄 qdrant_service.py     # Vector database operations
│   │   └── 📄 analytics_service.py  # Analytics and reporting
│   ├── 📁 database/                 # Database layer
│   │   ├── 📄 __init__.py
│   │   ├── 📄 connection.py         # Database connections and setup
│   │   └── 📄 repositories.py       # Data access layer
│   └── 📁 utils/                    # Utility modules
│       ├── 📄 __init__.py
│       ├── 📄 logger.py             # Logging configuration
│       ├── 📄 text_processor.py     # Text processing utilities
│       └── 📄 validators.py         # Input validation utilities
├── 📁 config/                       # Configuration files
│   ├── 📄 __init__.py
│   └── 📄 settings.py              # Application settings and config
├── 📁 tests/                        # Test suite
│   ├── 📄 conftest.py              # Test configuration
│   ├── 📄 test_api.py              # API endpoint tests
│   ├── 📄 test_services.py         # Service layer tests
│   └── 📄 test_models.py           # Model validation tests
├── 📁 docs/                         # Documentation
│   ├── 📄 APPROACH.md              # Design decisions and architecture
│   ├── 📄 API.md                   # API documentation
│   └── 📄 DEPLOYMENT.md            # Deployment guide
├── 📁 scripts/                      # Utility scripts
│   ├── 📄 setup.sh                 # Automated setup script
│   └── 📄 test_data.py             # Test data generation
├── 📁 sample_papers/                # Test dataset
│   ├── 📄 paper_1.pdf              # Sample research papers
│   ├── 📄 paper_2.pdf
│   ├── 📄 paper_3.pdf
│   ├── 📄 paper_4.pdf
│   └── 📄 paper_5.pdf
├── 📁 uploads/                      # File upload directory (created at runtime)
├── 📁 logs/                         # Application logs (created at runtime)
├── 📄 requirements.txt              # Python dependencies
├── 📄 .env.example                  # Environment configuration template
├── 📄 docker-compose.yml            # Docker services orchestration
├── 📄 Dockerfile                    # Application container definition
├── 📄 test_queries.json             # Test queries for evaluation
├── 📄 README.md                     # This file
├── 📄 SUBMISSION_GUIDE.md           # Submission instructions
└── 📄 PULL_REQUEST_TEMPLATE.md      # PR template
```

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)
```bash
# Clone the repository
git clone <your-repo-url>
cd research-paper-rag-assessment

# Run the automated setup script
./scripts/setup.sh

# Update configuration
cp .env.example .env
# Edit .env with your configuration

# Start the application
source venv/bin/activate
python src/main.py
```

### Option 2: Manual Setup
```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment
cp .env.example .env
# Edit .env file with your configuration

# 4. Start required services
docker-compose up -d qdrant postgres

# 5. Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# 6. Start the application
python src/main.py
```

## 🔧 Configuration

### Environment Variables (.env file)
```env
# Application
DEBUG=false
HOST=0.0.0.0
PORT=8000

# Database (choose one)
DATABASE_URL=postgresql://username:password@localhost:5432/research_rag
# OR
MONGODB_URL=mongodb://localhost:27017

# Vector Database
QDRANT_HOST=localhost
QDRANT_PORT=6333

# LLM Configuration
LLM_PROVIDER=ollama  # ollama, deepseek, openai
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3

# Embedding Model
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# RAG Settings
MAX_CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K_RETRIEVAL=5
```

## 📡 API Endpoints

### Papers Management
- `POST /api/papers/upload` - Upload a research paper
- `GET /api/papers/` - List all papers
- `GET /api/papers/{id}` - Get paper details
- `DELETE /api/papers/{id}` - Delete a paper
- `GET /api/papers/{id}/stats` - Get paper statistics

### Query Processing
- `POST /api/queries/` - Submit a query
- `GET /api/queries/history` - Get query history
- `GET /api/queries/{id}` - Get query details
- `POST /api/queries/{id}/feedback` - Submit feedback

### Analytics
- `GET /api/analytics/` - Get comprehensive analytics
- `GET /api/analytics/popular` - Get popular topics
- `GET /api/analytics/performance` - Get performance metrics

## 🧪 Testing

### Run Tests
```bash
# Activate virtual environment
source venv/bin/activate

# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_api.py

# Run tests with verbose output
pytest -v
```

### Test with Sample Data
```bash
# Upload sample papers
curl -X POST "http://localhost:8000/api/papers/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_papers/paper_1.pdf"

# Query example
curl -X POST "http://localhost:8000/api/queries/" \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main contribution of the transformer paper?",
    "top_k": 5,
    "include_citations": true
  }'
```

## 🐳 Docker Deployment

### Development with Docker Compose
```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f rag-app

# Stop services
docker-compose down
```

### Production Deployment
```bash
# Build the application image
docker build -t research-rag:latest .

# Run with external databases
docker run -d \
  --name research-rag \
  -p 8000:8000 \
  -e DATABASE_URL=postgresql://user:pass@host:5432/db \
  -e QDRANT_HOST=qdrant-host \
  research-rag:latest
```

## 📊 System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │────│   FastAPI       │────│   Services      │
│   (Optional)    │    │   Application   │    │   Layer         │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                       │
                                ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   PostgreSQL    │    │     Qdrant      │    │   Ollama/LLM    │
│   (Metadata)    │    │  (Vectors)      │    │   Service       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Component Responsibilities

1. **API Layer** (`src/api/`): HTTP request handling, validation, routing
2. **Service Layer** (`src/services/`): Business logic, RAG pipeline, integrations
3. **Models** (`src/models/`): Data structures, validation schemas
4. **Database Layer** (`src/database/`): Data persistence, connections
5. **Utils** (`src/utils/`): Cross-cutting concerns, helpers

## 🔍 Key Features

### Intelligent Document Processing
- PDF text extraction with section awareness
- Semantic chunking with overlapping context
- Metadata extraction and storage

### Advanced RAG Pipeline
- Query embedding generation
- Vector similarity search with filtering
- Context-aware answer generation
- Citation tracking and confidence scoring

### Multi-LLM Support
- Ollama for local deployment
- DeepSeek API integration
- OpenAI compatibility
- Easy provider switching

### Comprehensive Analytics
- Query performance tracking
- Popular topics identification
- System health monitoring
- Usage statistics

## 🛠️ Development

### Code Quality
```bash
# Format code
black src/

# Lint code
flake8 src/

# Type checking
mypy src/
```

### Adding New Features
1. Create models in `src/models/`
2. Implement business logic in `src/services/`
3. Add API endpoints in `src/api/`
4. Write tests in `tests/`
5. Update documentation

## 📋 Health Checks

### Application Health
```bash
curl http://localhost:8000/health
```

### Service Dependencies
```bash
# Qdrant
curl http://localhost:6333/health

# PostgreSQL
pg_isready -h localhost -p 5432 -U username

# Ollama
curl http://localhost:11434/api/tags
```

## 🔒 Security Considerations

- Input validation for all endpoints
- File type and size restrictions
- SQL injection prevention
- Environment-based configuration
- CORS protection
- Rate limiting support

## 📈 Performance Optimization

- Async/await throughout the application
- Connection pooling for databases
- Batch processing for embeddings
- Caching strategies for frequent queries
- Memory-efficient text processing

## 🎯 Production Checklist

- [ ] Update `.env` with production values
- [ ] Set up proper database with backups
- [ ] Configure logging and monitoring
- [ ] Set up reverse proxy (nginx/traefik)
- [ ] Enable HTTPS/SSL
- [ ] Configure rate limiting
- [ ] Set up health checks
- [ ] Configure auto-scaling (if using cloud)

## 🐛 Troubleshooting

### Common Issues

1. **Port conflicts**: Ensure ports 8000, 6333, 5432 are available
2. **Memory issues**: Adjust embedding model or chunk size
3. **PDF processing fails**: Check file permissions and size limits
4. **Database connection errors**: Verify connection strings and service status
5. **Ollama model not found**: Run `ollama pull llama3`

### Debugging
```bash
# Check application logs
tail -f logs/app.log

# Check Docker service logs
docker-compose logs -f service-name

# Test database connections
python -c "from src.database.connection import test_postgres_connection; import asyncio; asyncio.run(test_postgres_connection())"
```

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Sentence Transformers](https://www.sbert.net/)
- [Ollama Documentation](https://ollama.ai/docs)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run quality checks
6. Submit a pull request

---

For detailed design decisions and architecture explanation, see [docs/APPROACH.md](docs/APPROACH.md).