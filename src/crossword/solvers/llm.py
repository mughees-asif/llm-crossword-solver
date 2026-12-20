"""
Everything that talks to the language model, shared by all solvers.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import openai
from openai import AzureOpenAI
from unidecode import unidecode

from ...utils.types import Clue

logger = logging.getLogger(__name__)

# Errors that may go away on their own. Others, such as a bad API key, are raised.
TRANSIENT_ERRORS = (
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)


@dataclass(frozen=True)
class Candidate:
    """A possible answer and how sure the model is of it, from 0 to 1."""

    answer: str
    confidence: float


class LLMError(Exception):
    """Raised when the model gives no usable reply after every retry."""


def create_client() -> AzureOpenAI:
    """Create an Azure OpenAI client from environment variables."""
    return AzureOpenAI(
        api_version=os.getenv("OPENAI_API_VERSION"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    )


def default_model() -> str:
    """Return the Azure deployment to use when none is given."""
    return os.getenv("AZURE_OPENAI_DEPLOYMENT") or "gpt-4o"


def normalise_answer(text: str) -> str:
    """Convert an answer to the form used in a grid: "Dog's dinner" -> "DOGSDINNER"."""
    return "".join(char for char in unidecode(text) if char.isalnum()).upper()


def parse_candidates(
    reply: Dict[str, Any], clues: List[Clue]
) -> Dict[int, List[Candidate]]:
    """
    Read candidates from a reply like {"1": [{"answer": "CAT", "confidence": 0.9}]}.

    The list can also be under a "candidates" key, next to the model's explanation.
    Plain answers, such as {"1": ["CAT", "PET"]}, are accepted too.

    Args:
        reply: The model's reply, keyed by the clue's position in the prompt (from 1).
        clues: The clues in the prompt, in order.

    Returns:
        Candidates that fit, in the model's order, keyed by the clue's index in `clues`.
    """
    candidates = {}
    for index, clue in enumerate(clues):
        entries = reply.get(str(index + 1), [])
        if isinstance(entries, dict) and "candidates" in entries:
            entries = entries["candidates"]
        if not isinstance(entries, list):
            entries = [entries]

        found: Dict[str, Candidate] = {}
        for rank, entry in enumerate(entries):
            confidence = 0.5 / (rank + 1)  # Used when the model doesn't give one
            if isinstance(entry, dict):
                confidence = _read_confidence(entry.get("confidence"), confidence)
                entry = entry.get("answer")
            if not isinstance(entry, str):
                continue
            answer = normalise_answer(entry)
            if len(answer) == clue.length and answer not in found:
                found[answer] = Candidate(answer, confidence)
        candidates[index] = list(found.values())
    return candidates


def _read_confidence(value: Any, default: float) -> float:
    if not isinstance(value, (int, float)):
        return default
    return max(0.0, min(1.0, float(value)))


class JsonLLM:
    """Asks the model for JSON objects, retrying when a call or its reply fails."""

    def __init__(
        self,
        client: AzureOpenAI,
        model: str,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        self.client = client
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def ask(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """
        Send the prompts and return the reply as a dictionary.

        Raises:
            LLMError: If no attempt gave a usable reply.
        """
        for attempt in range(self.max_retries):
            if attempt:
                time.sleep(self.retry_delay * 2 ** (attempt - 1))
            try:
                return self._ask_once(system_prompt, user_prompt)
            except (*TRANSIENT_ERRORS, ValueError) as error:
                logger.warning("LLM attempt %d failed: %s", attempt + 1, error)

        raise LLMError(f"No usable reply after {self.max_retries} attempts")

    def _ask_once(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        reply = json.loads(response.choices[0].message.content or "")
        if not isinstance(reply, dict):
            raise ValueError("Reply is not a JSON object")
        return reply
