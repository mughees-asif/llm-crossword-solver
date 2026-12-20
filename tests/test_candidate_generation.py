"""How both solvers turn clues into candidate answers."""

import httpx
import openai
import pytest

from src.crossword.crossword import CrosswordPuzzle
from src.crossword.solvers import CrosswordSolver, CrypticSolver
from src.utils.types import Clue, Direction
from tests.fakes import FakeClient, replies

SOLVERS = [CrosswordSolver, CrypticSolver]


def make_puzzle(texts, length=3):
    clues = [
        Clue(
            number=row + 1,
            text=text,
            direction=Direction.ACROSS,
            length=length,
            row=row,
            col=0,
        )
        for row, text in enumerate(texts)
    ]
    return CrosswordPuzzle(width=length, height=len(texts), clues=clues)


def generate(solver, puzzle):
    """Return the candidate answers for each clue, without their confidence."""
    candidates = solver._generate_candidate_answers(puzzle.clues, "easy")
    return {i: [c.answer for c in found] for i, found in candidates.items()}


@pytest.mark.parametrize("solver_class", SOLVERS)
def test_retries_a_failed_call(solver_class):
    error = openai.APIConnectionError(
        request=httpx.Request("POST", "https://example.test")
    )
    client = FakeClient(replies(error, {"1": ["CAT"]}))
    solver = solver_class(client=client, retry_delay=0)

    assert generate(solver, make_puzzle(["Feline"])) == {0: ["CAT"]}


@pytest.mark.parametrize("solver_class", SOLVERS)
def test_answers_are_matched_to_clues_across_batches(solver_class):
    """Each clue text names its answer, so any mix-up between batches shows."""
    words = ["ANT", "BAT", "CAT", "DOG", "EEL", "FOX", "GNU", "HEN"]

    def reply(prompt):
        found = sorted((prompt.index(f"<{w}>"), w) for w in words if f"<{w}>" in prompt)
        return {str(i + 1): [word] for i, (_, word) in enumerate(found)}

    solver = solver_class(client=FakeClient(reply))

    candidates = generate(solver, make_puzzle([f"<{w}>" for w in words]))

    assert candidates == {i: [word] for i, word in enumerate(words)}


@pytest.mark.parametrize("solver_class", SOLVERS)
def test_one_failed_batch_does_not_lose_the_others(solver_class):
    def reply(prompt):
        return "not json" if "Sixth" in prompt else {"1": ["CAT"]}

    solver = solver_class(client=FakeClient(reply), retry_delay=0)

    candidates = generate(solver, make_puzzle(["Feline"] + ["Other"] * 4 + ["Sixth"]))

    assert candidates[0] == ["CAT"]
    assert candidates[5] == []


@pytest.mark.parametrize("solver_class", SOLVERS)
def test_prompt_describes_multi_word_answers(solver_class):
    client = FakeClient(lambda prompt: {})

    generate(
        solver_class(client=client), make_puzzle(["Greek tragedy (7,3)"], length=10)
    )

    assert "2 words: 7+3 letters" in client.calls[0]["messages"][-1]["content"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Greek tragedy (7,3)", [7, 3]),
        ("Elliptical shape (4)", [4]),
        ("Ladies and gents feel excited (5-4)", [5, 4]),
        ("Feline friend", None),
        ("Year (1999) of note", None),
    ],
)
def test_parse_length_pattern(text, expected):
    solver = CrosswordSolver(client=FakeClient(lambda prompt: {}))

    assert solver.parse_length_pattern(text) == expected
