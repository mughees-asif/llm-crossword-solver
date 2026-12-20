"""Asking again about unsolved clues, using letters from crossing answers."""

import pytest

from src.crossword.crossword import CrosswordPuzzle
from src.crossword.solvers import CrosswordSolver, CrypticSolver
from src.utils.types import Clue, Direction
from tests.fakes import FakeClient

SOLVERS = [CrosswordSolver, CrypticSolver]


@pytest.fixture
def puzzle():
    """
    C A T
    O . E
    W . N
    """
    clues = [
        Clue(number=1, text="Feline", direction="across", length=3, row=0, col=0),
        Clue(number=1, text="Farm animal", direction="down", length=3, row=0, col=0),
        Clue(number=2, text="Fingers", direction="down", length=3, row=0, col=2),
    ]
    return CrosswordPuzzle(width=3, height=3, clues=clues)


def entries(puzzle):
    return [
        "".join(char or "_" for char in puzzle.get_current_clue_chars(clue))
        for clue in puzzle.clues
    ]


def model(answer):
    """
    Build a client that answers each clue line with `answer(line)`.

    `answer` returns (answer, confidence), or None when it doesn't know.
    """

    def reply(prompt):
        lines = [line for line in prompt.splitlines() if line[:1].isdigit()]
        found = {}
        for number, line in enumerate(lines, start=1):
            result = answer(line)
            if result:
                found[str(number)] = [{"answer": result[0], "confidence": result[1]}]
        return found

    return FakeClient(reply)


@pytest.mark.parametrize("solver_class", SOLVERS)
def test_crossing_letters_help_solve_a_missing_clue(puzzle, solver_class):
    def answer(line):
        if "Farm animal" in line:
            return ("COW", 0.8) if "C__" in line else None
        return ("CAT", 0.9) if "Feline" in line else ("TEN", 0.9)

    client = model(answer)

    assert entries(solver_class(client=client).solve(puzzle)) == ["CAT", "COW", "TEN"]
    assert len(client.calls) == 2


def test_a_rejected_answer_is_replaced_using_its_crossings(puzzle):
    """COW and TEN both clash with DOG, and together they point to CAT."""

    def answer(line):
        if "Feline" in line:
            return ("CAT", 0.9) if "C_T" in line else ("DOG", 0.9)
        return ("COW", 0.6) if "Farm animal" in line else ("TEN", 0.6)

    solved = CrosswordSolver(client=model(answer)).solve(puzzle)

    assert entries(solved) == ["CAT", "COW", "TEN"]


def test_a_placed_answer_is_checked_when_a_crossing_clue_disagrees(puzzle):
    """DOG beats COW at first, so the clue for DOG is asked again as well."""

    def answer(line):
        if "Feline" in line:
            return ("CAT", 0.9) if "__T" in line else ("DOT", 0.9)
        return ("COW", 0.6) if "Farm animal" in line else ("TEN", 0.6)

    solved = CrosswordSolver(client=model(answer)).solve(puzzle)

    assert entries(solved) == ["CAT", "COW", "TEN"]


def test_a_solved_puzzle_is_not_asked_about_again(puzzle):
    answers = {"Feline": "CAT", "Farm animal": "COW", "Fingers": "TEN"}
    client = model(
        lambda line: next((a, 0.9) for text, a in answers.items() if text in line)
    )

    CrosswordSolver(client=client).solve(puzzle)

    assert len(client.calls) == 1


def test_the_same_question_is_not_repeated(puzzle):
    """The model never solves one clue, and its crossing letters never change."""
    client = model(lambda line: ("CAT", 0.9) if "Feline" in line else None)

    solved = CrosswordSolver(client=client, max_rounds=10).solve(puzzle)

    assert entries(solved) == ["CAT", "C__", "T__"]
    assert len(client.calls) == 2


def test_refinement_can_be_turned_off(puzzle):
    client = model(lambda line: ("CAT", 0.9) if "Feline" in line else None)

    CrosswordSolver(client=client, max_rounds=0).solve(puzzle)

    assert len(client.calls) == 1
