"""Checks that a clean install can import and run every entry point."""

import importlib

import pytest

from src.crossword.create import CrosswordCreator
from src.utils.types import Direction
from src.utils.utils import load_puzzle


@pytest.mark.parametrize(
    "module",
    ["main", "run_all_puzzles", "src.crossword.create", "src.crossword.download"],
)
def test_module_imports(module):
    importlib.import_module(module)


def test_created_puzzle_can_be_loaded_again(tmp_path):
    creator = CrosswordCreator(width=3, height=3, title="Tiny Puzzle")
    creator.add_entry(1, Direction.ACROSS, "Feline friend", "cat", 0, 0)
    creator.save_puzzle(tmp_path)

    puzzle = load_puzzle(str(tmp_path / "Tiny_Puzzle.json"))

    assert [clue.answer for clue in puzzle.clues] == ["CAT"]
