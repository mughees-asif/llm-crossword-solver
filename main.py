"""
Main script to solve crossword puzzles using LLM.
"""

import argparse
import logging
import time
from dotenv import load_dotenv

from src.utils.utils import load_puzzle
from src.crossword.solvers.solver_factory import SolverFactory

# Load environment variables from .env file
load_dotenv()


def solve_puzzle(puzzle_file, verbose=False, model=None, puzzle_type="auto", max_rounds=3):
    """
    Solve a crossword puzzle.

    Args:
        puzzle_file: Path to the puzzle file.
        verbose: Whether to print verbose output.
        model: The Azure deployment to use. Read from the environment if omitted.
        puzzle_type: "standard", "cryptic", or "auto" to detect it from the clues.
        max_rounds: How many times to ask again about unsolved clues.

    Returns:
        The solved puzzle and the time taken.
    """
    # Load the puzzle
    start_time = time.time()
    puzzle = load_puzzle(puzzle_file)

    if verbose:
        print(f"Loaded puzzle with {len(puzzle.clues)} clues")
        print(f"Grid size: {puzzle.width}x{puzzle.height}")

    # Use the factory to create an appropriate solver
    solver = SolverFactory.create_solver(
        puzzle=puzzle,
        model=model,
        verbose=verbose,
        puzzle_type=puzzle_type,
        max_rounds=max_rounds,
    )

    # Solve the puzzle
    solved_puzzle = solver.solve(puzzle, verbose=verbose)

    end_time = time.time()
    solve_time = end_time - start_time

    return solved_puzzle, solve_time


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Solve a crossword puzzle using LLM."
    )
    parser.add_argument(
        "--puzzle", 
        type=str, 
        default="data/easy.json", 
        help="Path to the puzzle file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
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
        "--verbose",
        action="store_true",
        help="Print verbose output",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    print(f"Solving puzzle: {args.puzzle}")
    solved_puzzle, solve_time = solve_puzzle(
        puzzle_file=args.puzzle,
        verbose=args.verbose,
        model=args.model,
        puzzle_type=args.type,
        max_rounds=args.rounds,
    )

    print("\n--- Solved Puzzle ---")
    print(solved_puzzle)
    print(f"\nTime taken: {solve_time:.2f} seconds")
    print(
        f"Is complete: {solved_puzzle.validate_all()}"
    )


if __name__ == "__main__":
    main()
