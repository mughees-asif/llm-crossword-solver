import json

import pytest

import run_all_puzzles
from src.crossword.crossword import CrosswordPuzzle
from src.crossword.solvers.llm import Candidate
from src.evaluation import score_puzzle
from src.utils.types import Clue
from tests.fakes import FakeClient


def make_puzzle(with_answers=True):
    """CAT across, with COW running down from its first letter."""
    clues = [
        Clue(number=1, text="Feline", direction="across", length=3, row=0, col=0),
        Clue(number=1, text="Farm animal", direction="down", length=3, row=0, col=0),
    ]
    if with_answers:
        clues[0].answer, clues[1].answer = "CAT", "COW"
    return CrosswordPuzzle(width=3, height=3, clues=clues)


def test_scores_a_partly_wrong_grid():
    puzzle = make_puzzle()
    puzzle.set_clue_chars(puzzle.clues[0], list("CAR"))
    candidates = {0: [Candidate("CAR", 0.9), Candidate("CAT", 0.1)], 1: []}

    score = score_puzzle(puzzle, candidates)

    # The five cells should read C, A, T, O and W. C and A are right.
    assert score.letter_accuracy == 2 / 5
    assert score.clue_accuracy == 0
    assert score.candidate_recall == 1 / 2


def test_scores_a_perfect_grid():
    puzzle = make_puzzle()
    puzzle.reveal_all()

    score = score_puzzle(puzzle, {0: [], 1: []})

    assert (score.letter_accuracy, score.clue_accuracy) == (1, 1)


def test_puzzle_without_answers_has_no_score():
    assert score_puzzle(make_puzzle(with_answers=False), {0: [], 1: []}) is None


@pytest.fixture
def fake_model(monkeypatch):
    """Answer the two clues in make_puzzle, using 10 tokens per call."""
    client = FakeClient(lambda prompt: {"1": ["CAT"], "2": ["COW"]}, tokens=(7, 3))
    monkeypatch.setattr("src.crossword.solvers.solver.create_client", lambda: client)
    return client


def test_benchmark_accepts_folders_and_saves_results(tmp_path, fake_model, capsys):
    puzzles = tmp_path / "puzzles"
    puzzles.mkdir()
    for name in ("a", "b"):
        (puzzles / f"{name}.json").write_text(make_puzzle().model_dump_json())
    (puzzles / "notes.txt").write_text("Not a puzzle")
    output = tmp_path / "results.json"

    run_all_puzzles.main([str(puzzles), "--output", str(output)])

    results = json.loads(output.read_text())
    assert [r["puzzle"] for r in results] == ["a", "b"]
    assert results[0]["letter_accuracy"] == 1
    assert results[0]["tokens"] == 10
    assert "Average" in capsys.readouterr().out


def test_benchmark_handles_a_puzzle_without_answers(tmp_path, fake_model, capsys):
    path = tmp_path / "unknown.json"
    path.write_text(make_puzzle(with_answers=False).model_dump_json())

    run_all_puzzles.main([str(path)])

    assert "n/a" in capsys.readouterr().out
