"""
Chooses which candidate answers to write in the grid.

This module only sees clue positions and candidates, never the answer key.
"""

import logging
from typing import Dict, List, Set, Tuple

from ...utils.types import Clue
from .llm import Candidate

logger = logging.getLogger(__name__)

# Added to every answer's score, so even a wild guess beats an empty entry
FILL_BONUS = 0.05
# Limit per group of clashing clues. The best fill found so far is used after this.
MAX_STEPS = 100_000

Choice = Tuple[int, str]


def best_fill(
    clues: List[Clue], candidates: Dict[int, List[Candidate]]
) -> Dict[int, str]:
    """
    Choose answers that agree where they cross, with the highest total confidence.

    A clue is left out when all its candidates clash with better choices, so one
    bad or missing answer doesn't affect the rest of the grid.

    Returns:
        The chosen answers, keyed by clue index.
    """
    scores = {
        (index, candidate.answer): candidate.confidence + FILL_BONUS
        for index, options in candidates.items()
        for candidate in options
    }
    clashes = _find_clashes(clues, list(scores))

    chosen = {}
    for group in _group_clashing_clues(clashes):
        options = {
            index: sorted(
                (choice for choice in scores if choice[0] == index),
                key=lambda choice: -scores[choice],
            )
            for index in group
        }
        chosen.update(_best_choices(options, scores, clashes))
    return chosen


def crossing_pattern(index: int, clues: List[Clue], chosen: Dict[int, str]) -> str:
    """Return the letters that crossing answers give a clue, such as "C_T"."""
    letters = {
        cell: letter
        for other, answer in chosen.items()
        if other != index
        for cell, letter in zip(clues[other].cells(), answer)
    }
    return "".join(letters.get(cell, "_") for cell in clues[index].cells())


def clues_in_doubt(
    clues: List[Clue],
    candidates: Dict[int, List[Candidate]],
    chosen: Dict[int, str],
) -> List[int]:
    """
    Return the clues worth asking about again.

    These are the clues without a chosen answer, and the clues whose chosen answer
    clashes with the model's first choice for one of those.
    """
    unsolved = [index for index in range(len(clues)) if index not in chosen]
    rejected = [
        (index, max(candidates[index], key=lambda c: c.confidence).answer)
        for index in unsolved
        if candidates[index]
    ]
    clashes = _find_clashes(clues, rejected + list(chosen.items()))
    contested = {
        other
        for choice in rejected
        for other, _ in clashes[choice]
        if other in chosen
    }
    return sorted(contested.union(unsolved))


def merge_candidates(
    old: List[Candidate], new: List[Candidate]
) -> List[Candidate]:
    """Combine candidates, keeping the higher confidence for repeated answers."""
    merged: Dict[str, Candidate] = {}
    for candidate in old + new:
        known = merged.get(candidate.answer)
        if known is None or candidate.confidence > known.confidence:
            merged[candidate.answer] = candidate
    return list(merged.values())


def _find_clashes(clues: List[Clue], choices: List[Choice]) -> Dict[Choice, Set[Choice]]:
    """Map each choice to those that need a different letter in a shared cell."""
    by_cell: Dict[Tuple[int, int], List[Tuple[Choice, str]]] = {}
    for choice in choices:
        index, answer = choice
        for cell, letter in zip(clues[index].cells(), answer):
            by_cell.setdefault(cell, []).append((choice, letter))

    clashes: Dict[Choice, Set[Choice]] = {choice: set() for choice in choices}
    for uses in by_cell.values():
        for choice, letter in uses:
            clashes[choice].update(
                other
                for other, other_letter in uses
                if other[0] != choice[0] and other_letter != letter
            )
    return clashes


def _group_clashing_clues(clashes: Dict[Choice, Set[Choice]]) -> List[Set[int]]:
    """Split the clues into groups that can be solved separately."""
    neighbours: Dict[int, Set[int]] = {}
    for (index, _), others in clashes.items():
        neighbours.setdefault(index, set()).update(other for other, _ in others)

    groups = []
    ungrouped = set(neighbours)
    while ungrouped:
        group = set()
        to_visit = [ungrouped.pop()]
        while to_visit:
            index = to_visit.pop()
            group.add(index)
            found = neighbours[index] & ungrouped
            ungrouped -= found
            to_visit.extend(found)
        groups.append(group)
    return groups


def _best_choices(
    options: Dict[int, List[Choice]],
    scores: Dict[Choice, float],
    clashes: Dict[Choice, Set[Choice]],
) -> Dict[int, str]:
    """Find the best choices for one group of clues using branch and bound."""
    # Starting with the most confident clues finds a good fill early
    order = sorted(options, key=lambda index: -scores[options[index][0]])

    # The most that the clues from each position onwards could still add
    remaining = [0.0] * (len(order) + 1)
    for position in reversed(range(len(order))):
        top_score = scores[options[order[position]][0]]
        remaining[position] = remaining[position + 1] + top_score

    best: List[Choice] = []
    best_score = 0.0
    steps = 0

    def explore(position: int, chosen: List[Choice], score: float) -> None:
        nonlocal best, best_score, steps
        steps += 1
        if score > best_score:
            best, best_score = list(chosen), score
        if steps > MAX_STEPS or score + remaining[position] <= best_score:
            return

        for choice in options[order[position]]:
            if clashes[choice].isdisjoint(chosen):
                explore(position + 1, chosen + [choice], score + scores[choice])
        explore(position + 1, chosen, score)

    explore(0, [], 0.0)
    if steps > MAX_STEPS:
        logger.warning("Search stopped early; the fill may not be the best possible")
    return dict(best)
