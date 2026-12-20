"""
Factory module to create appropriate crossword solvers based on puzzle characteristics.
"""

import logging
import re
from typing import Optional

from openai import AzureOpenAI

from ..crossword import CrosswordPuzzle
from .cryptic_solver import CrypticSolver
from .solver import CrosswordSolver

logger = logging.getLogger(__name__)

SOLVERS = {"standard": CrosswordSolver, "cryptic": CrypticSolver}

# Words that often signal wordplay
CRYPTIC_INDICATORS = [
    # Anagrams
    "arranged",
    "mixed",
    "confused",
    "disturbed",
    "muddled",
    "chaotic",
    "broken",
    "damaged",
    # Hidden answers
    "within",
    "hidden in",
    "concealed in",
    "part of",
    "held by",
    # Homophones
    "sounds like",
    "we hear",
    "they say",
    "audibly",
    # Reversals
    "back",
    "return",
    "reversed",
    "backwards",
    # First and last letters
    "heads",
    "initially",
    "first",
    "finally",
    "ultimately",
]
INDICATOR_PATTERN = re.compile(rf"\b({'|'.join(CRYPTIC_INDICATORS)})\b", re.IGNORECASE)
LENGTH_PATTERN = re.compile(r"\s*\([\d,\s-]+\)$")

# Cryptic clues are short sentences, while standard clues are brief definitions
MIN_CRYPTIC_WORDS = 6
MIN_INDICATOR_SHARE = 0.25


class SolverFactory:
    """
    Factory class to create appropriate solvers based on puzzle characteristics.
    """

    @staticmethod
    def create_solver(
        puzzle: CrosswordPuzzle,
        client: Optional[AzureOpenAI] = None,
        model: Optional[str] = None,
        verbose: bool = False,
        puzzle_type: str = "auto",
        max_rounds: int = 3,
        cache_dir: Optional[str] = None,
    ) -> CrosswordSolver:
        """
        Create an appropriate solver based on puzzle characteristics.

        Args:
            puzzle: The crossword puzzle to solve.
            client: The OpenAI client to use. Created from the environment if omitted.
            model: The Azure deployment to use. Read from the environment if omitted.
            verbose: Whether to print verbose output.
            puzzle_type: "standard", "cryptic", or "auto" to detect it from the clues.
            max_rounds: How many times to ask again about unsolved clues.
            cache_dir: Folder for saving and reusing the model's replies. Off if omitted.

        Returns:
            An appropriate CrosswordSolver instance.
        """
        if puzzle_type == "auto":
            is_cryptic = SolverFactory._is_cryptic_puzzle(puzzle)
            puzzle_type = "cryptic" if is_cryptic else "standard"
        if puzzle_type not in SOLVERS:
            raise ValueError(f"Unknown puzzle type: {puzzle_type}")

        if verbose:
            logger.info(f"Using the {puzzle_type} solver")
        return SOLVERS[puzzle_type](
            client=client, model=model, max_rounds=max_rounds, cache_dir=cache_dir
        )

    @staticmethod
    def _is_cryptic_puzzle(puzzle: CrosswordPuzzle) -> bool:
        """
        Determine if a puzzle is cryptic from its clue lengths and wording.

        This is a rule of thumb. Set the puzzle type when it guesses wrong.

        Args:
            puzzle: The crossword puzzle to analyze.

        Returns:
            True if the puzzle appears to be cryptic, False otherwise.
        """
        texts = [LENGTH_PATTERN.sub("", clue.text.strip()) for clue in puzzle.clues]
        if not texts:
            return False

        average_words = sum(len(text.split()) for text in texts) / len(texts)
        with_indicator = sum(bool(INDICATOR_PATTERN.search(text)) for text in texts)
        return (
            average_words >= MIN_CRYPTIC_WORDS
            or with_indicator / len(texts) >= MIN_INDICATOR_SHARE
        )
