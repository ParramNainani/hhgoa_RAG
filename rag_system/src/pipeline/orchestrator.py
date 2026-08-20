"""
RAG pipeline orchestrator.

Ties together retrieval, context assembly, query reformulation, and LLM
generation into a single coherent pipeline.  Key resilience features:

* **Retry with exponential back-off** on transient LLM errors
  (rate-limits, 5xx) via the ``tenacity`` library.
* **Conversational query reformulation** — a preceding LLM call rewrites
  the user's latest question into a standalone query given the chat
  history, avoiding retrieval degradation from anaphora and ellipsis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..retrieval.base import BaseRetriever, RetrievedChunk

logger = logging.getLogger(__name__)


# ── Retry configuration ────────────────────────────────────────────────
# Retries on rate-limit (429) and server errors (5xx).  The predicate
# catches both the typed ``RateLimitError`` and generic ``APIStatusError``
# whose HTTP code is ≥ 500.

def _is_transient(exc: BaseException) -> bool:
    """Return True for errors that are worth retrying."""
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code >= 500:
        return True
    if isinstance(exc, APIConnectionError):
        return True
    return False


_LLM_RETRY = retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError))
    | retry_if_exception_type(APIStatusError),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    reraise=True,
    before_sleep=lambda rs: logger.warning(
        "LLM call failed (%s), retrying in %.1fs …",
        rs.outcome.exception(),
        rs.next_action.sleep,
    ),
)


# ── Data classes ────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """Container for a single RAG pipeline response."""

    answer: str
    retrieved_chunks: List[RetrievedChunk]
    reformulated_query: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# ── System prompts ──────────────────────────────────────────────────────

_REFORMULATION_SYSTEM = (
    "You are a helpful assistant that rewrites the user's latest question "
    "into a fully self-contained, standalone question.  Use the chat history "
    "to resolve pronouns, coreferences, and implicit context.  Output ONLY "
    "the rewritten question — no preamble, no explanation."
)

_GENERATION_SYSTEM = (
    "You are a knowledgeable assistant.  Answer the user's question using "
    "ONLY the retrieved context below.  If the context does not contain "
    "enough information, say so explicitly — do NOT fabricate an answer.\n\n"
    "### Retrieved Context\n{context}"
)


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline.

    Args:
        retriever:     A ``BaseRetriever`` instance to use for document lookup.
        llm_model:     OpenAI model name for both reformulation and generation.
        openai_client: An optional pre-configured ``OpenAI`` client.  If not
                       supplied, one is created from the ``OPENAI_API_KEY``
                       environment variable.
        top_k:         Number of chunks to retrieve.
        temperature:   Sampling temperature for the generation call.
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        llm_model: str = "gpt-4o-mini",
        openai_client: Optional[OpenAI] = None,
        top_k: int = 5,
        temperature: float = 0.2,
    ):
        self.retriever = retriever
        self.llm_model = llm_model
        self.client = openai_client or OpenAI()
        self.top_k = top_k
        self.temperature = temperature

    # ── LLM call with retry ─────────────────────────────────────────────
    @_LLM_RETRY
    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> str:
        """Low-level chat-completion call wrapped in retry logic.

        Retries automatically on ``RateLimitError``, ``APIConnectionError``,
        and HTTP 5xx via the ``@_LLM_RETRY`` decorator.
        """
        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature if temperature is not None else self.temperature,
        )
        return response.choices[0].message.content.strip()

    # ── Query reformulation ─────────────────────────────────────────────
    def _reformulate_query(
        self,
        query: str,
        chat_history: List[Dict[str, str]],
    ) -> str:
        """Rewrite *query* into a standalone question using chat history.

        If there is no history the original query is returned unchanged,
        saving an LLM round-trip.
        """
        if not chat_history:
            return query

        history_text = "\n".join(
            f"{msg['role'].upper()}: {msg['content']}" for msg in chat_history
        )
        user_prompt = (
            f"Chat history:\n{history_text}\n\n"
            f"Latest user question: {query}\n\n"
            "Rewrite the latest question as a standalone question."
        )
        return self._call_llm(
            _REFORMULATION_SYSTEM, user_prompt, temperature=0.0
        )

    # ── Context assembly ────────────────────────────────────────────────
    @staticmethod
    def _build_context(chunks: List[RetrievedChunk]) -> str:
        """Concatenate retrieved chunk texts into a numbered context block."""
        parts: List[str] = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(f"[{i}] (id={chunk.chunk_id})\n{chunk.text}")
        return "\n\n".join(parts)

    # ── Public API ──────────────────────────────────────────────────────
    def generate(
        self,
        query: str,
        chat_history: List[Dict[str, str]] | None = None,
    ) -> RAGResponse:
        """Run the full RAG pipeline for a single user query.

        Steps:
        1. Reformulate *query* into a standalone question (if history exists).
        2. Retrieve top-k relevant chunks.
        3. Assemble context and call the LLM for a grounded answer.

        Args:
            query:        The raw user question.
            chat_history: A list of ``{"role": ..., "content": ...}`` dicts
                          representing prior conversation turns.

        Returns:
            A ``RAGResponse`` containing the answer, retrieved chunks,
            and the reformulated query.
        """
        chat_history = chat_history or []

        # Step 1 — Reformulate
        standalone_query = self._reformulate_query(query, chat_history)
        logger.info("Standalone query: %s", standalone_query)

        # Step 2 — Retrieve
        chunks = self.retriever.retrieve(standalone_query, k=self.top_k)
        logger.info("Retrieved %d chunks", len(chunks))

        # Step 3 — Generate
        context = self._build_context(chunks)
        system_prompt = _GENERATION_SYSTEM.format(context=context)
        answer = self._call_llm(system_prompt, standalone_query)

        return RAGResponse(
            answer=answer,
            retrieved_chunks=chunks,
            reformulated_query=standalone_query,
            metadata={
                "model": self.llm_model,
                "top_k": self.top_k,
            },
        )
