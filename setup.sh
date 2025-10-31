#!/bin/bash

# Setup script for Research Paper RAG System

echo "🚀 Setting up Research Paper RAG System..."

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p uploads logs sample_papers

# Check if .env exists, if not create from .env.example
if [ ! -f .env ]; then
    echo "📝 Creating .env file from .env.example..."
    cp .env.example .env
    echo "⚠️  Please edit .env file with your configuration!"
else
    echo "✅ .env file already exists"
fi

# Check if Python virtual environment exists
if [ ! -d "venv" ]; then
    echo "🐍 Creating Python virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📦 Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Download NLTK data
echo "📚 Downloading NLTK data..."
python3 -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "⚠️  Docker is not running. Please start Docker to run Qdrant."
else
    echo "🐳 Docker is running"
    
    # Check if Qdrant container exists
    if [ ! "$(docker ps -q -f name=qdrant)" ]; then
        echo "🚀 Starting Qdrant container..."
        docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
            -v $(pwd)/qdrant_storage:/qdrant/storage \
            qdrant/qdrant
    else
        echo "✅ Qdrant container is already running"
    fi
fi

# Check if PostgreSQL is accessible
echo "🗄️  Checking PostgreSQL connection..."
if command -v psql &> /dev/null; then
    echo "PostgreSQL client found"
else
    echo "⚠️  PostgreSQL client not found. Install it with:"
    echo "   Ubuntu/Debian: sudo apt-get install postgresql-client"
    echo "   macOS: brew install postgresql"
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "📋 Next steps:"
echo "1. Edit .env file with your configuration (database, API keys, etc.)"
echo "2. Ensure PostgreSQL is running and accessible"
echo "3. Ensure Qdrant is running (docker ps to check)"
echo "4. Run the application:"
echo "   python src/main.py"
echo ""
echo "📚 Or use uvicorn directly:"
echo "   uvicorn src.main:app --reload --host 0.0.0.0 --port 8000"
echo ""
