"""
LLM-as-a-Judge groundedness check.

Implements a two-stage hallucination detection pipeline:

1. **Claim decomposition** — the LLM breaks the candidate answer into a list
   of atomic factual claims.
2. **Claim verification** — for every claim, the LLM judges whether it is
   *supported*, *unsupported*, or *contradicted* by the retrieved context.

If **any** claim is *unsupported* or *contradicted*, the answer is considered
**not grounded** and the function returns ``False``.

Both LLM calls are wrapped in the same ``tenacity`` retry decorator used by
the pipeline orchestrator.
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


# ── Retry decorator ────────────────────────────────────────────────────

_RETRY = retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APIStatusError)),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    reraise=True,
)


# ── Prompt templates ───────────────────────────────────────────────────

_DECOMPOSE_SYSTEM = (
    "You are a precise fact-extraction assistant.  Given an answer, extract "
    "every distinct factual claim it makes.  Output a JSON array of strings, "
    "one element per claim.  Do NOT include opinions, hedges, or meta-"
    "commentary — only verifiable factual statements.\n\n"
    "Example output:\n"
    '["The Eiffel Tower is in Paris.", "It was built in 1889."]'
)

_VERIFY_SYSTEM = (
    "You are a rigorous fact-checker.  Given a CLAIM and a CONTEXT, decide "
    "whether the claim is:\n"
    '  • "supported"    — the context contains evidence that confirms the claim.\n'
    '  • "unsupported"  — the context does not mention the claim at all.\n'
    '  • "contradicted" — the context contains evidence that contradicts the claim.\n\n'
    "Respond with EXACTLY one JSON object: "
    '{"verdict": "<supported|unsupported|contradicted>", "reasoning": "<brief explanation>"}'
)


# ── Internal helpers ────────────────────────────────────────────────────

@_RETRY
def _call_llm(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.0,
) -> str:
    """Thin wrapper around the ChatCompletion API with retry."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def _parse_json_array(text: str) -> List[str]:
    """Best-effort extraction of a JSON string array from LLM output."""
    # Try direct parse first.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except json.JSONDecodeError:
        pass

    # Fall back to regex extraction of a JSON array.
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass

    # Last resort: split by newlines and strip list markers.
    lines = [
        re.sub(r"^[\-\*\d+\.\)]+\s*", "", line).strip('" ')
        for line in text.splitlines()
        if line.strip()
    ]
    return [l for l in lines if l]


def _parse_verdict(text: str) -> str:
    """Extract the verdict string from the verifier's JSON output."""
    try:
        obj = json.loads(text)
        return obj.get("verdict", "unsupported").lower()
    except json.JSONDecodeError:
        # Graceful fallback: look for the keyword in raw text.
        lower = text.lower()
        if "supported" in lower and "unsupported" not in lower:
            return "supported"
        if "contradicted" in lower:
            return "contradicted"
        return "unsupported"


# ── Public API ──────────────────────────────────────────────────────────

def check_groundedness(
    answer: str,
    context: str,
    model: str = "gpt-4o-mini",
    client: Optional[OpenAI] = None,
    strict: bool = True,
) -> bool:
    """Determine whether *answer* is factually grounded in *context*.

    Args:
        answer:  The candidate answer to verify.
        context: The retrieved context that the answer should be based on.
        model:   OpenAI model to use for both decomposition and verification.
        client:  Optional pre-configured ``OpenAI`` client.
        strict:  If ``True`` (default), return ``False`` when *any* claim is
                 unsupported or contradicted.  If ``False``, tolerate up to
                 one unsupported claim (useful for soft guardrails).

    Returns:
        ``True`` if the answer is grounded; ``False`` otherwise.
    """
    client = client or OpenAI()

    # ── Stage 1: Decompose the answer into atomic claims ────────────────
    logger.info("Decomposing answer into claims …")
    raw_claims = _call_llm(
        client, model, _DECOMPOSE_SYSTEM,
        f"Answer to decompose:\n{answer}",
    )
    claims = _parse_json_array(raw_claims)

    if not claims:
        logger.warning("No claims extracted — treating answer as grounded.")
        return True

    logger.info("Extracted %d claims", len(claims))

    # ── Stage 2: Verify each claim against the context ──────────────────
    failed_claims: List[str] = []

    for claim in claims:
        user_prompt = f"CLAIM: {claim}\n\nCONTEXT:\n{context}"
        raw_verdict = _call_llm(client, model, _VERIFY_SYSTEM, user_prompt)
        verdict = _parse_verdict(raw_verdict)
        logger.debug("Claim: %s → %s", claim, verdict)

        if verdict != "supported":
            failed_claims.append(claim)
            logger.warning("Unsupported/contradicted claim: %s", claim)

            # Early-exit in strict mode.
            if strict:
                return False

    # Non-strict mode: allow at most 1 unsupported claim.
    if not strict and len(failed_claims) > 1:
        return False

    return len(failed_claims) == 0 if strict else True
