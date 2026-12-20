"""
Scores a solved grid against the answer key.

Only this module compares the two. The solvers never see the key.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from .crossword.crossword import CrosswordPuzzle
from .crossword.solvers.llm import Candidate


@dataclass(frozen=True)
class Score:
    """How close a grid is to the answer key. Each value is from 0 to 1."""

    letter_accuracy: float  # Cells with the right letter
    clue_accuracy: float  # Clues with every letter right
    candidate_recall: float  # Clues whose right answer the model suggested


def score_puzzle(
    puzzle: CrosswordPuzzle, candidates: Dict[int, List[Candidate]]
) -> Optional[Score]:
    """
    Score a solved puzzle, or return None if its data has no answers.

    When only some clues have answers, the score covers just those clues.
    """
    key = {
        index: clue.answer.upper()
        for index, clue in enumerate(puzzle.clues)
        if clue.answer
    }
    if not key:
        return None

    letters = {}
    right_clues = 0
    for index, answer in key.items():
        clue = puzzle.clues[index]
        entry = puzzle.get_current_clue_chars(clue)
        right_clues += entry == list(answer)
        for cell, letter, expected in zip(clue.cells(), entry, answer):
            letters[cell] = letter == expected
    suggested = sum(
        any(candidate.answer == answer for candidate in candidates.get(index, []))
        for index, answer in key.items()
    )

    return Score(
        letter_accuracy=sum(letters.values()) / len(letters),
        clue_accuracy=right_clues / len(key),
        candidate_recall=suggested / len(key),
    )
