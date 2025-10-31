# DeepSeek API Configuration

## ✅ Configuration Complete

The system has been successfully configured to use DeepSeek API instead of Gemini.

## Changes Made

### 1. Environment Configuration (`.env`)
```bash
LLM_PROVIDER=deepseek  # Changed from gemini
DEEPSEEK_API_KEY=sk-13aada1f6406407581d4db87cc856031
DEEPSEEK_MODEL=deepseek-chat
```

### 2. LLM Service Updated (`src/services/llm_service.py`)
- Added multi-provider support (Gemini, DeepSeek, OpenAI, Ollama)
- Implemented `_generate_deepseek()` method using OpenAI-compatible API
- DeepSeek uses chat completions endpoint: `https://api.deepseek.com/v1/chat/completions`

### 3. Settings Configuration (`config/settings.py`)
```python
DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
```

## Current Status

### ✅ Working Components
- Backend server running on http://0.0.0.0:8000
- LLM service initialized with DeepSeek provider
- API requests correctly formatted for DeepSeek
- Vector search and embedding generation working
- Query citations successfully retrieved

### ⚠️ API Key Issue
**Error**: `402 - Insufficient Balance`

The DeepSeek API key in the configuration has insufficient credits. You need to:

1. **Check your DeepSeek account balance**: https://platform.deepseek.com/
2. **Add credits** to your account, or
3. **Get a new API key** with available credits

## Test Results

### Query Test
```bash
curl -X POST http://localhost:8000/api/queries/ \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is blockchain sustainability?",
    "confidence_threshold": 0.3,
    "paper_ids": [42, 43, 44, 45]
  }'
```

**Result**:
- ✅ Vector search successful (5 citations retrieved)
- ✅ Citations with relevance scores (0.62-0.66)
- ❌ LLM answer generation failed with "Error from DeepSeek API: 402"
- Error: "Insufficient Balance"

## How to Fix

### Option 1: Add Credits to DeepSeek Account
1. Visit https://platform.deepseek.com/
2. Log in with your account
3. Add credits/balance to your account
4. The current API key will work automatically

### Option 2: Use a New API Key
1. Get a new API key from DeepSeek with available credits
2. Update `.env` file:
   ```bash
   DEEPSEEK_API_KEY=your-new-api-key-here
   ```
3. Restart the backend:
   ```bash
   pkill -f "python src/main.py"
   cd /home/apurbo/Videos/UpscaleBD/research-paper-rag-assessment
   source venv/bin/activate
   python src/main.py > logs/server.log 2>&1 &
   ```

### Option 3: Switch to Another Provider

#### Use Gemini (Free Tier Available)
```bash
# In .env file
LLM_PROVIDER=gemini
GEMINI_API_KEY="AIzaSyB3GnVemRGzjDq2bg6hhcjNj9T4bQshH34"
```

#### Use Ollama (Free, Local)
```bash
# Install Ollama first: https://ollama.ai/
ollama pull llama3

# In .env file
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
```

## DeepSeek API Details

### Endpoint
```
POST https://api.deepseek.com/v1/chat/completions
```

### Request Format
```json
{
  "model": "deepseek-chat",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Your question here"}
  ],
  "max_tokens": 1000,
  "temperature": 0.7
}
```

### Headers
```
Content-Type: application/json
Authorization: Bearer YOUR_API_KEY
```

### Pricing (as of 2024)
- Input: $0.14 per 1M tokens
- Output: $0.28 per 1M tokens
- Minimum balance required: Usually $5-10

## Verification

### Check LLM Provider
```bash
grep "LLM_PROVIDER" .env
# Should show: LLM_PROVIDER=deepseek
```

### Check Server Logs
```bash
tail -50 logs/server.log | grep -i "llm\|deepseek"
```

Should see:
```
INFO - Initialized LLM service with provider: deepseek, model: deepseek-chat
```

## Next Steps

1. **Immediate**: Add credits to DeepSeek account or get a new API key
2. **Alternative**: Switch to Gemini (currently working) or Ollama (free, local)
3. **Test**: Run a query after fixing the API key issue

## Support

- DeepSeek Documentation: https://platform.deepseek.com/docs
- DeepSeek Dashboard: https://platform.deepseek.com/usage
- API Pricing: https://platform.deepseek.com/pricing

---

**System Status**: ✅ Configured correctly, ⚠️ Waiting for API key with credits
