"""
Main script to solve crossword puzzles using LLM.
"""

import argparse
import logging
import time
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

from src.crossword.crossword import CrosswordPuzzle
from src.crossword.solvers.llm import Usage
from src.crossword.solvers.solver_factory import SolverFactory
from src.evaluation import Score, score_puzzle
from src.utils.utils import load_puzzle

# Load environment variables from .env file
load_dotenv()

CACHE_DIR = ".cache/llm"


@dataclass
class SolveResult:
    """A solved puzzle and how the run went."""

    puzzle: CrosswordPuzzle
    seconds: float
    usage: Usage
    score: Optional[Score]  # None if the puzzle has no answers to check against


def solve_puzzle(puzzle_file, verbose=False, **solver_options) -> SolveResult:
    """
    Solve a crossword puzzle.

    Args:
        puzzle_file: Path to the puzzle file.
        verbose: Whether to print verbose output.
        solver_options: Options for SolverFactory.create_solver, such as the model.
    """
    start_time = time.time()
    puzzle = load_puzzle(puzzle_file)

    if verbose:
        print(f"Loaded puzzle with {len(puzzle.clues)} clues")
        print(f"Grid size: {puzzle.width}x{puzzle.height}")

    solver = SolverFactory.create_solver(puzzle, verbose=verbose, **solver_options)
    solver.solve(puzzle, verbose=verbose)

    return SolveResult(
        puzzle=puzzle,
        seconds=time.time() - start_time,
        usage=solver.llm.usage,
        score=score_puzzle(puzzle, solver.candidates),
    )


def add_solver_options(parser):
    """Add the options shared by main.py and run_all_puzzles.py."""
    parser.add_argument(
        "--model",
        help="Azure OpenAI deployment to use (default: AZURE_OPENAI_DEPLOYMENT or gpt-4o)",
    )
    parser.add_argument(
        "--type",
        choices=["auto", "standard", "cryptic"],
        default="auto",
        help="Type of puzzle (default: detect it from the clues)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Times to ask again about unsolved clues, using crossing letters (default: 3)",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help=f"Save model replies in {CACHE_DIR} and reuse them for repeated questions",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose output",
    )


def read_solver_options(args):
    """Set up logging and return the options to pass to solve_puzzle."""
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    return {
        "verbose": args.verbose,
        "model": args.model,
        "puzzle_type": args.type,
        "max_rounds": args.rounds,
        "cache_dir": CACHE_DIR if args.cache else None,
    }


def main(argv=None):
    """Main function."""
    parser = argparse.ArgumentParser(description="Solve a crossword puzzle using LLM.")
    parser.add_argument(
        "--puzzle",
        default="data/easy.json",
        help="Path to the puzzle file (default: data/easy.json)",
    )
    add_solver_options(parser)
    args = parser.parse_args(argv)

    print(f"Solving puzzle: {args.puzzle}")
    result = solve_puzzle(args.puzzle, **read_solver_options(args))

    print("\n--- Solved Puzzle ---")
    print(result.puzzle)
    print(f"\nTime taken: {result.seconds:.2f} seconds")
    print(f"Model calls: {result.usage.calls} ({result.usage.tokens} tokens)")
    if result.score:
        print(f"Letters right: {result.score.letter_accuracy:.0%}")
        print(f"Clues right: {result.score.clue_accuracy:.0%}")


if __name__ == "__main__":
    main()
