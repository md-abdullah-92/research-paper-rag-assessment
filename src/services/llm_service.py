"""
LLM service for generating answers using multiple LLM providers.
Supports: Gemini, DeepSeek, OpenAI, Ollama
"""

import logging
from typing import Optional
import httpx
from config.settings import settings

logger = logging.getLogger(__name__)


class LLMService:
    """Service for interacting with various LLM providers."""

    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()
        self.client: Optional[httpx.AsyncClient] = None
        
        # Initialize provider-specific settings
        if self.provider == "gemini":
            self.api_key = settings.GEMINI_API_KEY
            model_name = getattr(settings, "GEMINI_MODEL", "gemini-2.5-flash")
            self.model_name = (
                model_name if model_name.startswith("models/") else f"models/{model_name}"
            )
            self.base_url = "https://generativelanguage.googleapis.com/v1beta"
            
        elif self.provider == "deepseek":
            self.api_key = settings.DEEPSEEK_API_KEY
            self.model_name = getattr(settings, "DEEPSEEK_MODEL", "deepseek-chat")
            self.base_url = getattr(settings, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            
        elif self.provider == "openai":
            self.api_key = settings.OPENAI_API_KEY
            self.model_name = getattr(settings, "OPENAI_MODEL", "gpt-3.5-turbo")
            self.base_url = "https://api.openai.com/v1"
            
        elif self.provider == "ollama":
            self.base_url = settings.OLLAMA_BASE_URL
            self.model_name = settings.OLLAMA_MODEL
            self.api_key = None
            
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
        
        logger.info(f"Initialized LLM service with provider: {self.provider}, model: {self.model_name}")

    async def _get_client(self) -> httpx.AsyncClient:
        """Ensure an async HTTP client is available."""
        if not self.client:
            self.client = httpx.AsyncClient(timeout=60.0)
        return self.client

    async def generate_answer(
        self,
        question: str,
        context: str,
        max_tokens: int = 500,
        temperature: float = 0.7,
    ) -> str:
        """
        Generate an answer using the configured LLM provider.
        Combines question and context into a structured prompt.
        """
        prompt = (
            f"Context:\n{context.strip()}\n\n"
            f"Question:\n{question.strip()}\n\n"
            "Provide a clear, factual, and concise answer based only on the context above. "
            "If the context doesn't have enough information, clearly say so."
        )

        try:
            if self.provider == "gemini":
                return await self._generate_gemini(prompt, max_tokens, temperature)
            elif self.provider == "deepseek":
                return await self._generate_deepseek(prompt, max_tokens, temperature)
            elif self.provider == "openai":
                return await self._generate_openai(prompt, max_tokens, temperature)
            elif self.provider == "ollama":
                return await self._generate_ollama(prompt, max_tokens, temperature)
            else:
                return f"Unsupported LLM provider: {self.provider}"

        except Exception as e:
            logger.exception(f"Error generating answer with {self.provider}: {e}")
            return f"Error generating response: {str(e)}"
    
    async def _generate_deepseek(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Generate answer using DeepSeek API (OpenAI-compatible)."""
        try:
            client = await self._get_client()
            url = f"{self.base_url}/v1/chat/completions"

            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": "You are a helpful research assistant. Provide accurate answers based on the given context."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": max(max_tokens, 1000),
                "temperature": temperature,
                "stream": False
            }

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

            response = await client.post(url, json=payload, headers=headers)

            if response.status_code != 200:
                logger.error(
                    f"DeepSeek API error: {response.status_code} - {response.text}"
                )
                return f"Error from DeepSeek API: {response.status_code}"

            data = response.json()
            return data["choices"][0]["message"]["content"].strip()

        except httpx.RequestError as e:
            logger.error(f"Network error while calling DeepSeek: {e}")
            return "Network error connecting to DeepSeek API."
        except Exception as e:
            logger.exception(f"Unexpected error in DeepSeek call: {e}")
            return f"Error generating response: {str(e)}"

    async def _generate_openai(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Generate answer using OpenAI API."""
        try:
            client = await self._get_client()
            url = f"{self.base_url}/chat/completions"

            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": "You are a helpful research assistant. Provide accurate answers based on the given context."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": max(max_tokens, 1000),
                "temperature": temperature,
            }

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

            response = await client.post(url, json=payload, headers=headers)

            if response.status_code != 200:
                logger.error(
                    f"OpenAI API error: {response.status_code} - {response.text}"
                )
                return f"Error from OpenAI API: {response.status_code}"

            data = response.json()
            return data["choices"][0]["message"]["content"].strip()

        except httpx.RequestError as e:
            logger.error(f"Network error while calling OpenAI: {e}")
            return "Network error connecting to OpenAI API."
        except Exception as e:
            logger.exception(f"Unexpected error in OpenAI call: {e}")
            return f"Error generating response: {str(e)}"

    async def _generate_ollama(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Generate answer using Ollama local model."""
        try:
            client = await self._get_client()
            url = f"{self.base_url}/api/generate"

            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max(max_tokens, 1000),
                    "temperature": temperature,
                }
            }

            response = await client.post(url, json=payload)

            if response.status_code != 200:
                logger.error(
                    f"Ollama API error: {response.status_code} - {response.text}"
                )
                return f"Error from Ollama API: {response.status_code}"

            data = response.json()
            return data.get("response", "").strip()

        except httpx.RequestError as e:
            logger.error(f"Network error while calling Ollama: {e}")
            return "Network error connecting to Ollama."
        except Exception as e:
            logger.exception(f"Unexpected error in Ollama call: {e}")
            return f"Error generating response: {str(e)}"

    async def _generate_gemini(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Generate answer using Google Gemini API."""
        try:
            client = await self._get_client()
            url = f"{self.base_url}/{self.model_name}:generateContent"

            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": max(max_tokens, 1000),
                    "temperature": temperature,
                    "topP": 0.9,
                    "topK": 40,
                },
            }

            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            }

            response = await client.post(url, json=payload, headers=headers)

            if response.status_code != 200:
                logger.error(
                    f"Gemini API error: {response.status_code} - {response.text}"
                )
                return f"Error from Gemini API: {response.status_code}"

            data = response.json()
            return self._parse_gemini_response(data)

        except httpx.RequestError as e:
            logger.error(f"Network error while calling Gemini: {e}")
            return "Network error connecting to Gemini API."
        except Exception as e:
            logger.exception(f"Unexpected error in Gemini call: {e}")
            return f"Error generating response: {str(e)}"

    def _parse_gemini_response(self, data: dict) -> str:
        """Extract the generated text safely from Gemini's JSON response."""
        try:
            candidates = data.get("candidates", [])
            if not candidates:
                return "No response candidates returned from Gemini."

            candidate = candidates[0]
            content = candidate.get("content", {})

            # Modern Gemini structure
            if "parts" in content and content["parts"]:
                text = content["parts"][0].get("text", "")
                return text.strip() or "Empty response from Gemini."

            # Fallback: older structure
            text = content.get("text") or candidate.get("text", "")
            return text.strip() or "No text content found in Gemini response."

        except Exception as e:
            logger.error(f"Failed to parse Gemini response: {e} | Raw: {data}")
            return "Error parsing Gemini API response."

    async def close(self):
        """Close the HTTP client when shutting down."""
        if self.client:
            await self.client.aclose()
            self.client = None
