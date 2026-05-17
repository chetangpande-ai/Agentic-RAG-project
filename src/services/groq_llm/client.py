import logging
from typing import Any, Dict, List, Optional

from groq import Groq
from src.config import Settings
from src.exceptions import GroqConnectionError, GroqLLMException, GroqTimeoutError
from src.services.ollama.prompts import RAGPromptBuilder, ResponseParser

logger = logging.getLogger(__name__)


class GroqLLMClient:
    """Client for Groq API — drop-in replacement for OpenAILLMClient."""

    def __init__(self, settings: Settings):
        self.api_key = settings.groq_api_key
        self.timeout = settings.groq_timeout
        self.model = settings.groq_model
        self.prompt_builder = RAGPromptBuilder()
        self.response_parser = ResponseParser()
        self._client: Optional[Groq] = None

    def _get_client(self) -> Groq:
        if self._client is None:
            self._client = Groq(
                api_key=self.api_key,
                timeout=float(self.timeout),
            )
        return self._client

    def get_langchain_model(self, model: str, temperature: float = 0.0):
        """Return a LangChain ChatGroq instance for use in agent nodes."""
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            api_key=self.api_key,
            temperature=temperature,
        )

    async def health_check(self) -> Dict[str, Any]:
        """Check Groq API connectivity."""
        try:
            client = self._get_client()
            # Groq doesn't have a direct models.list endpoint, so we test with a simple message
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": "Hello",
                    }
                ],
                max_tokens=10,
            )
            return {
                "status": "healthy",
                "message": "Groq API is reachable",
                "model": self.model,
            }
        except Exception as e:
            if "authentication" in str(e).lower() or "unauthorized" in str(e).lower():
                raise GroqLLMException(f"Groq authentication failed — check GROQ_API_KEY: {e}")
            elif "timeout" in str(e).lower():
                raise GroqTimeoutError(f"Groq API timed out: {e}")
            else:
                raise GroqConnectionError(f"Cannot reach Groq API: {e}")

    async def generate_rag_answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model: str = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a RAG answer using retrieved chunks via Groq chat completions."""
        if model is None:
            model = self.model

        try:
            prompt = self.prompt_builder.create_rag_prompt(query, chunks)
            client = self._get_client()

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful research assistant. Answer questions based only "
                            "on the provided context from academic papers. Be concise and accurate."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )

            answer = response.choices[0].message.content or ""

            sources = []
            seen_urls: set = set()
            for chunk in chunks:
                arxiv_id = chunk.get("arxiv_id")
                if arxiv_id:
                    arxiv_id_clean = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id
                    pdf_url = f"https://arxiv.org/pdf/{arxiv_id_clean}.pdf"
                    if pdf_url not in seen_urls:
                        sources.append(pdf_url)
                        seen_urls.add(pdf_url)

            citations = list(set(chunk.get("arxiv_id") for chunk in chunks if chunk.get("arxiv_id")))

            return {
                "answer": answer,
                "sources": sources,
                "citations": citations,
                "model": model,
            }
        except Exception as e:
            logger.error(f"Groq API error: {e}")
            raise GroqLLMException(f"Failed to generate RAG answer: {e}")

    async def generate_rag_answer_stream(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model: str = None,
        **kwargs,
    ):
        """Stream a RAG answer using retrieved chunks via Groq chat completions."""
        if model is None:
            model = self.model

        try:
            prompt = self.prompt_builder.create_rag_prompt(query, chunks)
            client = self._get_client()

            # Groq's streaming is slightly different — we need to handle it properly
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful research assistant. Answer questions based only "
                            "on the provided context from academic papers. Be concise and accurate."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                stream=True,
            )

            sources = []
            seen_urls: set = set()
            for chunk in chunks:
                arxiv_id = chunk.get("arxiv_id")
                if arxiv_id:
                    arxiv_id_clean = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id
                    pdf_url = f"https://arxiv.org/pdf/{arxiv_id_clean}.pdf"
                    if pdf_url not in seen_urls:
                        sources.append(pdf_url)
                        seen_urls.add(pdf_url)

            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield {
                        "content": chunk.choices[0].delta.content,
                        "sources": sources,
                        "model": model,
                    }

        except Exception as e:
            logger.error(f"Groq streaming API error: {e}")
            raise GroqLLMException(f"Failed to stream RAG answer: {e}")
