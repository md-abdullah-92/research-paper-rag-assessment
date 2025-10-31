#!/usr/bin/env python3
"""
Simple test script to verify the RAG system setup.
"""

import sys
import os

# Add the project directories to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
config_dir = os.path.join(project_root, '..', 'config')
sys.path.insert(0, project_root)
sys.path.insert(0, config_dir)

print("🚀 Testing Research Paper RAG System Setup...")
print(f"📁 Project root: {project_root}")
print(f"📁 Python path: {sys.path[:3]}...")

# Test basic imports
try:
    import fastapi
    print("✅ FastAPI imported successfully")
except ImportError as e:
    print(f"❌ FastAPI import failed: {e}")

try:
    import uvicorn
    print("✅ Uvicorn imported successfully")
except ImportError as e:
    print(f"❌ Uvicorn import failed: {e}")

try:
    from sentence_transformers import SentenceTransformer
    print("✅ Sentence Transformers imported successfully")
except ImportError as e:
    print(f"❌ Sentence Transformers import failed: {e}")

try:
    import qdrant_client
    print("✅ Qdrant client imported successfully")
except ImportError as e:
    print(f"❌ Qdrant client import failed: {e}")

# Test a simple FastAPI app
try:
    from fastapi import FastAPI
    
    app = FastAPI(title="RAG System Test", version="1.0.0")
    
    @app.get("/")
    def root():
        return {"message": "RAG System is working!", "status": "healthy"}
    
    @app.get("/health")
    def health():
        return {"status": "healthy", "services": {"api": "running"}}
    
    print("✅ FastAPI app created successfully")
    
    # Start the server
    print("🌐 Starting test server on http://localhost:8000")
    print("📖 API docs available at http://localhost:8000/docs")
    print("🔗 Health check at http://localhost:8000/health")
    print("\n💡 Press Ctrl+C to stop the server")
    
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

except Exception as e:
    print(f"❌ Error creating FastAPI app: {e}")
    sys.exit(1)