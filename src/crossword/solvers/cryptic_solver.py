"""
Specialized solver for cryptic crossword clues.
"""

from typing import NamedTuple

from .solver import CrosswordSolver


class Example(NamedTuple):
    """A solved clue that shows the model one type of wordplay."""

    technique: str
    clue: str
    answer: str
    explanation: str


EXAMPLES = [
    Example(
        "Double definition: two meanings of the same word",
        "Quick to go without food (4)",
        "FAST",
        "'Quick' and 'to go without food' both mean FAST",
    ),
    Example(
        "Anagram: rearranged letters, signalled by words like 'broken' or 'possibly'",
        "Listen, possibly, without a sound (6)",
        "SILENT",
        "anagram of LISTEN; definition 'without a sound'",
    ),
    Example(
        "Hidden word: signalled by words like 'some', 'in' or 'part of'",
        "Instrument found in old rum barrel (4)",
        "DRUM",
        "hidden in 'olD RUM'; definition 'instrument'",
    ),
    Example(
        "Charade: short words joined together",
        "Vehicle and favourite floor covering (6)",
        "CARPET",
        "CAR (vehicle) + PET (favourite); definition 'floor covering'",
    ),
    Example(
        "Container: one part inside another, signalled by 'keeping' or 'around'",
        "Beer keeping a decorator's supply (5)",
        "PAINT",
        "PINT (beer) around A; definition 'decorator's supply'",
    ),
    Example(
        "Reversal: signalled by words like 'back' or 'returned'",
        "Halt when cooking vessels are returned (4)",
        "STOP",
        "POTS (cooking vessels) reversed; definition 'halt'",
    ),
    Example(
        "Initial letters: signalled by words like 'heads of' or 'initially'",
        "Heads of some Thai organisations really make wild weather (5)",
        "STORM",
        "first letters of Some Thai Organisations Really Make; "
        "definition 'wild weather'",
    ),
    Example(
        "Homophone: signalled by words like 'we hear' or 'they say'",
        "Fruit for a couple, we hear (4)",
        "PEAR",
        "sounds like PAIR (a couple); definition 'fruit'",
    ),
    Example(
        "Deletion: removed letters, signalled by words like 'headless' or 'endless'",
        "Listening organ of headless bear (3)",
        "EAR",
        "BEAR without its first letter; definition 'listening organ'",
    ),
]


class CrypticSolver(CrosswordSolver):
    """A solver whose prompts explain how cryptic clues work."""

    def _system_prompt(self, difficulty: str) -> str:
        # Cryptic clues need the same prompt whatever the grid size
        examples = "\n".join(
            f"- {e.technique}.\n  Example: {e.clue} -> {e.answer} ({e.explanation})"
            for e in EXAMPLES
        )
        return (
            "You are an expert cryptic crossword solver with decades of experience.\n"
            "A cryptic clue has two parts: a definition of the answer, at the start or "
            "end of the clue, and wordplay that leads to the same answer. The surface "
            "reading is usually misleading. A clue can combine several of these "
            f"techniques:\n{examples}\n"
            "Split each clue into its definition and wordplay, and check that both "
            "lead to your answer."
        )

    def _reply_instructions(self) -> str:
        return (
            "For each clue, first work out the definition and the wordplay. Then give "
            "the best answer and up to 3 alternatives, each with a confidence from 0 "
            "to 1: how likely it is to be correct. Write multi-word answers without "
            "spaces (e.g., 'OEDIPUSREX' not 'OEDIPUS REX'). Format your response as a "
            "JSON object with clue numbers as keys, like this:\n"
            '{"1": {"definition": "without a sound", "wordplay": "anagram of LISTEN", '
            '"candidates": [{"answer": "SILENT", "confidence": 0.95}]}}'
        )
