import random
import time

from src.crossword.solvers.llm import Candidate
from src.crossword.solvers.search import best_fill
from src.utils.types import Clue, Direction
from src.utils.utils import load_puzzle


def clue(direction, row, col, length):
    return Clue(
        number=1, text="Clue", direction=direction, length=length, row=row, col=col
    )


# CAT across, with COW and TEAR running down from its first and last letters
CLUES = [
    clue(Direction.ACROSS, 0, 0, 3),
    clue(Direction.DOWN, 0, 0, 3),
    clue(Direction.DOWN, 0, 2, 4),
]


def pool(*candidates):
    return [Candidate(answer=a, confidence=c) for a, c in candidates]


def test_prefers_the_most_confident_consistent_answers():
    candidates = {
        0: pool(("CAT", 0.9), ("RAT", 0.3)),
        1: pool(("ROW", 0.4), ("COW", 0.8)),
        2: pool(("TEAR", 0.7)),
    }

    assert best_fill(CLUES, candidates) == {0: "CAT", 1: "COW", 2: "TEAR"}


def test_two_agreeing_answers_outweigh_one_confident_answer():
    candidates = {
        0: pool(("DOG", 0.9)),
        1: pool(("COW", 0.6)),
        2: pool(("TEAR", 0.6)),
    }

    assert best_fill(CLUES, candidates) == {1: "COW", 2: "TEAR"}


def test_clue_without_candidates_does_not_block_the_others():
    candidates = {0: pool(("CAT", 0.9)), 1: [], 2: pool(("TEAR", 0.9))}

    assert best_fill(CLUES, candidates) == {0: "CAT", 2: "TEAR"}


def test_fills_a_guess_the_model_has_no_confidence_in():
    assert best_fill(CLUES, {0: pool(("CAT", 0.0))}) == {0: "CAT"}


def test_large_noisy_puzzle_finishes_quickly_and_is_consistent():
    """Four random wrong answers per clue is far too many combinations to try."""
    rng = random.Random(0)
    clues = load_puzzle("data/cryptic.json").clues
    candidates = {
        i: pool(
            *(
                ("".join(rng.choices("AEIST", k=c.length)), rng.random())
                for _ in range(4)
            )
        )
        for i, c in enumerate(clues)
    }

    start = time.perf_counter()
    chosen = best_fill(clues, candidates)

    assert time.perf_counter() - start < 10
    letters = {}
    for index, answer in chosen.items():
        for cell, letter in zip(clues[index].cells(), answer):
            assert letters.setdefault(cell, letter) == letter
