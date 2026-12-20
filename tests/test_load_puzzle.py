import puz

from src.utils.utils import load_puzzle


def test_puz_clues_keep_their_printed_numbers(tmp_path):
    """
    C A T
    O . E
    W . N
    """
    source = puz.Puzzle()
    source.width = source.height = 3
    source.solution = "CATO.EW.N"
    source.fill = "----.--.-"
    source.clues = ["Feline friend", "Farm animal", "Number of fingers"]
    path = tmp_path / "tiny.puz"
    source.save(str(path))

    puzzle = load_puzzle(str(path))

    assert [(c.number, c.direction.value, c.answer) for c in puzzle.clues] == [
        (1, "across", "CAT"),
        (1, "down", "COW"),
        (2, "down", "TEN"),
    ]
