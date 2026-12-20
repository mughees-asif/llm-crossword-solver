"""
Benchmark the solver on several puzzles and score the results.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from tabulate import tabulate

from main import add_solver_options, read_solver_options, solve_puzzle

DEFAULT_PUZZLES = [
    "data/easy.json",
    "data/medium.json",
    "data/hard.json",
    "data/cryptic.json",
]
SCORE_NAMES = ["letter_accuracy", "clue_accuracy", "candidate_recall"]
HEADERS = [
    "Puzzle",
    "Clues",
    "Grid size",
    "Letters right",
    "Clues right",
    "Answer suggested",
    "Calls",
    "Tokens",
    "Time",
]


def find_puzzles(paths):
    """Expand folders into the .json and .puz files inside them."""
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += sorted(f for f in path.iterdir() if f.suffix in (".json", ".puz"))
        else:
            files.append(path)
    return files


def run_puzzle(path, options):
    """Solve one puzzle and return its results as a flat dictionary."""
    result = solve_puzzle(str(path), **options)
    print(result.puzzle)

    scores = asdict(result.score) if result.score else dict.fromkeys(SCORE_NAMES)
    return {
        "puzzle": path.stem,
        "clues": len(result.puzzle.clues),
        "grid_size": f"{result.puzzle.width}x{result.puzzle.height}",
        **scores,
        "calls": result.usage.calls,
        "tokens": result.usage.tokens,
        "seconds": round(result.seconds, 2),
    }


def format_summary(results):
    """Return the results as a table, ending with the average scores."""

    def percent(value):
        return "n/a" if value is None else f"{value:.0%}"

    rows = [
        [
            result["puzzle"],
            result["clues"],
            result["grid_size"],
            *(percent(result[name]) for name in SCORE_NAMES),
            result["calls"],
            result["tokens"],
            f"{result['seconds']:.2f}s",
        ]
        for result in results
    ]

    scored = [result for result in results if result[SCORE_NAMES[0]] is not None]
    if scored:
        averages = (
            sum(result[name] for result in scored) / len(scored) for name in SCORE_NAMES
        )
        rows.append(["Average", "", "", *map(percent, averages)])
    return tabulate(rows, headers=HEADERS, tablefmt="grid", disable_numparse=True)


def main(argv=None):
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Solve several puzzles and compare the results."
    )
    parser.add_argument(
        "puzzles",
        nargs="*",
        default=DEFAULT_PUZZLES,
        help="Puzzle files, or folders of them (default: the four sample puzzles)",
    )
    parser.add_argument("--output", help="Also save the results to this JSON file")
    add_solver_options(parser)
    args = parser.parse_args(argv)
    options = read_solver_options(args)

    results = []
    for path in find_puzzles(args.puzzles):
        print(f"\nSolving: {path}")
        results.append(run_puzzle(path, options))

    print("\nSummary of Results:")
    print(format_summary(results))
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
