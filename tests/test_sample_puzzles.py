"""Checks that the puzzles in data/ are valid."""

from pathlib import Path

import pytest

from src.crossword.solvers.llm import normalise_answer
from src.crossword.solvers.solver import CrosswordSolver
from src.utils.utils import load_puzzle
from tests.fakes import FakeClient

PUZZLES = sorted(Path("data").glob("*.json"))


@pytest.fixture(params=PUZZLES, ids=lambda path: path.stem)
def puzzle(request):
    return load_puzzle(str(request.param))


def test_answers_fit_the_grid_and_agree_where_they_cross(puzzle):
    letters = {}
    for clue in puzzle.clues:
        assert clue.answer == normalise_answer(clue.answer)
        assert len(clue.answer) == clue.length
        assert puzzle._validate_clue_chars_position(clue)
        for cell, letter in zip(clue.cells(), clue.answer):
            assert letters.setdefault(cell, letter) == letter


def test_lengths_in_clue_texts_match_the_answers(puzzle):
    solver = CrosswordSolver(client=FakeClient(lambda prompt: {}))
    for clue in puzzle.clues:
        words = solver.parse_length_pattern(clue.text)
        assert words is None or sum(words) == clue.length, clue.text


@pytest.mark.parametrize("name", ["hard", "cryptic"])
def test_clues_are_numbered_in_reading_order(name):
    """Across and down clues that start in the same cell share a number."""
    clues = load_puzzle(f"data/{name}.json").clues
    starts = sorted({(clue.row, clue.col) for clue in clues})

    for clue in clues:
        assert clue.number == starts.index((clue.row, clue.col)) + 1
