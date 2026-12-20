"""
Crossword Solver module that uses LLMs to solve crossword puzzles.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from openai import AzureOpenAI

from ..crossword import CrosswordPuzzle
from ...utils.types import Clue
from .llm import (
    Candidate,
    JsonLLM,
    LLMError,
    create_client,
    default_model,
    parse_candidates,
)
from .search import best_fill, clues_in_doubt, crossing_pattern, merge_candidates

logger = logging.getLogger(__name__)

BATCH_SIZE = 5  # Clues per API call
MAX_PARALLEL_CALLS = 4


class CrosswordSolver:
    """
    A class that uses LLM to solve crossword puzzles.
    """

    def __init__(
        self,
        client: Optional[AzureOpenAI] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        max_rounds: int = 3,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize the CrosswordSolver.

        Args:
            client: The OpenAI client to use. Created from the environment if omitted.
            model: The Azure deployment to use. Read from the environment if omitted.
            max_retries: Maximum number of retries for API calls.
            retry_delay: Seconds to wait before the first retry. Doubles each time.
            max_rounds: How many times to ask again about unsolved clues, using the
                letters from crossing answers. 0 asks about each clue only once.
            cache_dir: Folder for saving and reusing the model's replies. Off if omitted.
        """
        self.client = client or create_client()
        self.model = model or default_model()
        self.llm = JsonLLM(
            self.client, self.model, max_retries, retry_delay, cache_dir
        )
        self.max_rounds = max_rounds
        # Every answer the model suggested in the last solve, keyed by clue index
        self.candidates: Dict[int, List[Candidate]] = {}

    def parse_length_pattern(self, clue_text: str) -> Optional[List[int]]:
        """
        Extract length pattern from clue text.

        Examples:
        - "Greek tragedy (7,3)" -> [7, 3]
        - "Elliptical shape (4)" -> [4]
        - "Ladies and gents feel excited (5-4)" -> [5, 4]

        Args:
            clue_text: The clue text to parse

        Returns:
            List of word lengths, or None if no pattern found
        """
        match = re.search(r"\((\d+(?:\s*[,-]\s*\d+)*)\)$", clue_text.strip())
        if not match:
            return None
        return [int(length) for length in re.findall(r"\d+", match.group(1))]

    def solve(self, puzzle: CrosswordPuzzle, verbose: bool = False) -> CrosswordPuzzle:
        """
        Fill in as much of the puzzle as possible.

        Any answers in the puzzle data are ignored. Use them to score the result.

        Args:
            puzzle: The crossword puzzle to solve.
            verbose: Whether to print verbose output.

        Returns:
            The same puzzle, with the chosen answers in its grid.
        """
        # First, reset the puzzle to make sure we start fresh
        puzzle.reset()

        if verbose:
            logger.info(f"Solving puzzle with {len(puzzle.clues)} clues")
            logger.info(f"Grid size: {puzzle.width}x{puzzle.height}")

        # The model and the search only get copies without answers, so the answer
        # key can't influence the result
        clues = [clue.model_copy(update={"answer": None}) for clue in puzzle.clues]

        difficulty = self._determine_difficulty(puzzle)
        if verbose:
            logger.info(f"Determined puzzle difficulty: {difficulty}")

        candidates = self._generate_candidate_answers(clues, difficulty)
        if verbose:
            for index, clue in enumerate(clues):
                found = ", ".join(
                    f"{c.answer} ({c.confidence:.2f})" for c in candidates[index]
                )
                logger.info(f"Clue {index + 1}: '{clue.text}' - {found or 'no answer'}")

        self.candidates = candidates
        chosen = self._refine(clues, candidates, difficulty, verbose)
        for index, answer in chosen.items():
            puzzle.set_clue_chars(puzzle.clues[index], list(answer))
        if verbose:
            logger.info(f"Filled in {len(chosen)} of {len(clues)} clues")

        return puzzle

    def _refine(
        self,
        clues: List[Clue],
        candidates: Dict[int, List[Candidate]],
        difficulty: str,
        verbose: bool,
    ) -> Dict[int, str]:
        """
        Choose answers, then ask again about the clues that are still in doubt.

        New answers are added to `candidates`, and the whole grid is chosen again each
        round. This lets a better set of answers replace an earlier mistake.

        Returns:
            The chosen answers, keyed by clue index.
        """
        chosen = best_fill(clues, candidates)
        asked = set()

        for round_number in range(1, self.max_rounds + 1):
            questions = []
            for index in clues_in_doubt(clues, candidates, chosen):
                pattern = crossing_pattern(index, clues, chosen)
                # Skip clues with no letters to add, or with every letter known
                has_new_letters = pattern.strip("_") and "_" in pattern
                if has_new_letters and (index, pattern) not in asked:
                    questions.append((index, pattern))
            if not questions:
                break
            asked.update(questions)
            if verbose:
                logger.info(f"Round {round_number}: asking about {len(questions)} clues")

            found = self._generate_candidate_answers(
                [clues[index] for index, _ in questions],
                difficulty,
                [pattern for _, pattern in questions],
            )
            for position, (index, _) in enumerate(questions):
                candidates[index] = merge_candidates(
                    candidates[index], found[position]
                )
            chosen = best_fill(clues, candidates)

        return chosen

    def _determine_difficulty(self, puzzle: CrosswordPuzzle) -> str:
        """
        Determine the difficulty of the puzzle based on its size.

        Args:
            puzzle: The crossword puzzle.

        Returns:
            String indicating difficulty: 'easy', 'medium' or 'hard'
        """
        if puzzle.width <= 5 and puzzle.height <= 5:
            return "easy"
        elif puzzle.width <= 8 and puzzle.height <= 8:
            return "medium"
        else:
            return "hard"

    def _generate_candidate_answers(
        self,
        clues: List[Clue],
        difficulty: str,
        patterns: Optional[List[str]] = None,
    ) -> Dict[int, List[Candidate]]:
        """
        Generate candidate answers for each clue using LLM.

        Args:
            clues: The clues to answer.
            difficulty: The determined difficulty.
            patterns: The known letters of each answer, such as "C_T".

        Returns:
            Dictionary mapping clue indexes to lists of candidate answers.
        """
        starts = range(0, len(clues), BATCH_SIZE)

        def generate(start: int) -> Dict[int, List[Candidate]]:
            batch = slice(start, start + BATCH_SIZE)
            try:
                return self._generate_batch_candidates(
                    clues[batch], difficulty, patterns[batch] if patterns else None
                )
            except LLMError as error:
                logger.error("No answers for clues from %d: %s", start + 1, error)
                return {}

        with ThreadPoolExecutor(MAX_PARALLEL_CALLS) as pool:
            batches = list(pool.map(generate, starts))

        return {
            index: batches[index // BATCH_SIZE].get(index % BATCH_SIZE, [])
            for index in range(len(clues))
        }

    def _generate_batch_candidates(
        self,
        clues: List[Clue],
        difficulty: str,
        patterns: Optional[List[str]] = None,
    ) -> Dict[int, List[Candidate]]:
        """
        Generate candidate answers for a batch of clues using LLM.

        Args:
            clues: The batch of clues to process.
            difficulty: The determined difficulty.
            patterns: The known letters of each answer in the batch.

        Returns:
            Dictionary mapping batch indexes to lists of candidate answers.
        """
        reply = self.llm.ask(
            self._system_prompt(difficulty), self._user_prompt(clues, patterns)
        )
        return parse_candidates(reply, clues)

    def _system_prompt(self, difficulty: str) -> str:
        """Return the system prompt for the given difficulty."""
        if difficulty == "hard":
            return (
                "You are an expert crossword solver with extensive knowledge of "
                "vocabulary, trivia, and wordplay. For each clue, provide the most "
                "likely answer that fits the length requirement."
            )
        return (
            "You are helping to solve a crossword puzzle. For each clue, provide the "
            "most likely answer that fits the length requirement."
        )

    def _user_prompt(
        self, clues: List[Clue], patterns: Optional[List[str]] = None
    ) -> str:
        """Return the user prompt: the clues, then the required reply format."""
        lines = [
            f"{index + 1}. {self._describe_clue(clue)}"
            for index, clue in enumerate(clues)
        ]
        sections = ["Please solve the following crossword clues:"]
        if patterns:
            lines = [f"{line} [{pattern}]" for line, pattern in zip(lines, patterns)]
            sections.append(
                "The letters in square brackets come from crossing answers and are "
                "probably right. Each _ is an unknown letter. Prefer answers that "
                "match, and give low confidence to any that fit the letters but not "
                "the clue."
            )
        sections += ["\n".join(lines), self._reply_instructions()]
        return "\n\n".join(sections)

    def _describe_clue(self, clue: Clue) -> str:
        """Return the clue text with its answer length and word structure."""
        words = self.parse_length_pattern(clue.text)
        if words and len(words) > 1:
            lengths = "+".join(map(str, words))
            return f"{clue.text} (This is {len(words)} words: {lengths} letters)"
        return f"{clue.text} ({clue.length} letters)"

    def _reply_instructions(self) -> str:
        """Return the part of the user prompt that asks for JSON."""
        return (
            "For each clue, provide the best answer and up to 3 alternatives. "
            "For multi-word answers, provide them as single words without spaces "
            "(e.g., 'OEDIPUSREX' not 'OEDIPUS REX'). Give each answer a confidence "
            "from 0 to 1: how likely it is to be correct. "
            "Format your response as a JSON object with clue numbers as keys and "
            "the most likely answer first, like this:\n"
            '{"1": [{"answer": "CAT", "confidence": 0.9}, '
            '{"answer": "PET", "confidence": 0.05}]}'
        )
