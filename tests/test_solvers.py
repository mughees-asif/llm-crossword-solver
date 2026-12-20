import pytest
from unittest.mock import Mock

from src.crossword.crossword import CrosswordPuzzle
from src.utils.types import Clue, Direction
from src.crossword.solvers.solver import CrosswordSolver
from src.crossword.solvers.cryptic_solver import EXAMPLES, CrypticSolver
from src.crossword.solvers.solver_factory import SolverFactory
from src.utils.utils import load_puzzle
from tests.fakes import FakeClient


def entries(puzzle):
    """Return what the grid shows for each clue, with _ for empty cells."""
    return [
        "".join(char or "_" for char in puzzle.get_current_clue_chars(clue))
        for clue in puzzle.clues
    ]


@pytest.fixture(autouse=True)
def no_deployment_setting(monkeypatch):
    """Keep the default model the same whatever the developer's environment."""
    monkeypatch.delenv("AZURE_OPENAI_DEPLOYMENT", raising=False)


@pytest.fixture
def mock_client():
    """Create a mock OpenAI client for testing."""
    mock = Mock()
    # Mock the response for chat completions
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message = Mock()
    mock_response.choices[0].message.content = '{"1": ["CAT"], "2": ["COW"], "3": ["TEAR"]}'
    mock.chat.completions.create.return_value = mock_response
    return mock


@pytest.fixture
def simple_puzzle():
    """
    Creates a 5x5 puzzle with this layout:
    C A T - -
    O - E - -
    W - A - -
    - - R - -
    - - - - -
    """
    clues = [
        Clue(
            number=1,
            text="Feline friend",
            direction=Direction.ACROSS,
            length=3,
            row=0,
            col=0,
            answer="CAT"
        ),
        Clue(
            number=2,
            text="Dairy farm animal",
            direction=Direction.DOWN,
            length=3,
            row=0,
            col=0,
            answer="COW"
        ),
        Clue(
            number=3,
            text="A drop of sadness",
            direction=Direction.DOWN,
            length=4,
            row=0,
            col=2,
            answer="TEAR"
        )
    ]
    return CrosswordPuzzle(width=5, height=5, clues=clues)


@pytest.fixture
def cryptic_puzzle():
    """
    Creates a simple puzzle with cryptic clues
    """
    clues = [
        Clue(
            number=1,
            text="Feline friend arranged in cage (3)",
            direction=Direction.ACROSS,
            length=3,
            row=0,
            col=0,
            answer="CAT"
        ),
        Clue(
            number=2,
            text="Animal sounds like how (3)",
            direction=Direction.DOWN,
            length=3,
            row=0,
            col=0,
            answer="COW"
        )
    ]
    return CrosswordPuzzle(width=5, height=5, clues=clues)


class TestCrosswordSolver:
    def test_init(self, mock_client):
        solver = CrosswordSolver(client=mock_client)
        assert solver.client == mock_client
        assert solver.model == "gpt-4o"  # Default model

    def test_solve_fills_the_grid_from_the_model(self, simple_puzzle, mock_client):
        solved_puzzle = CrosswordSolver(client=mock_client).solve(simple_puzzle)

        assert entries(solved_puzzle) == ["CAT", "COW", "TEAR"]
        assert all(clue.answered for clue in solved_puzzle.clues)

    @pytest.mark.parametrize("has_answer_key", [True, False])
    def test_answer_key_does_not_change_the_result(self, simple_puzzle, has_answer_key):
        """The model prefers RAT and ROW, which fit each other but are wrong."""
        if not has_answer_key:
            for clue in simple_puzzle.clues:
                clue.answer = None
        client = FakeClient(
            lambda prompt: {"1": ["RAT", "CAT"], "2": ["ROW", "COW"], "3": ["TEAR"]}
        )

        solved_puzzle = CrosswordSolver(client=client).solve(simple_puzzle)

        assert entries(solved_puzzle) == ["RAT", "ROW", "TEAR"]

    def test_one_unanswered_clue_leaves_the_rest_filled(self, simple_puzzle):
        client = FakeClient(lambda prompt: {"1": ["CAT"], "2": [], "3": ["TEAR"]})

        solved_puzzle = CrosswordSolver(client=client, max_rounds=0).solve(simple_puzzle)

        assert entries(solved_puzzle) == ["CAT", "C__", "TEAR"]

    def test_determine_difficulty(self, simple_puzzle, mock_client):
        solver = CrosswordSolver(client=mock_client)
        difficulty = solver._determine_difficulty(simple_puzzle)
        assert difficulty == "easy"
        
        # Test with more clues
        # Create a puzzle with more clues
        large_clues = []
        for i in range(25):
            large_clues.append(
                Clue(
                    number=i+1,
                    text=f"Clue {i+1}",
                    direction=Direction.ACROSS if i % 2 == 0 else Direction.DOWN,
                    length=3,
                    row=i % 10,
                    col=i % 10,
                    answer="ABC"
                )
            )
        large_puzzle = CrosswordPuzzle(width=15, height=15, clues=large_clues)
        difficulty = solver._determine_difficulty(large_puzzle)
        assert difficulty == "hard"


class TestCrypticSolver:
    def test_init(self, mock_client):
        solver = CrypticSolver(client=mock_client)
        assert solver.client == mock_client
        assert solver.model == "gpt-4o"  # Default model

    @pytest.mark.parametrize("example", EXAMPLES, ids=lambda e: e.answer)
    def test_prompt_examples_fit_their_stated_length(self, mock_client, example):
        solver = CrypticSolver(client=mock_client)

        assert solver.parse_length_pattern(example.clue) == [len(example.answer)]

    def test_reads_answers_given_with_their_explanation(self, cryptic_puzzle):
        reply = {
            "1": {
                "definition": "Feline friend",
                "wordplay": "Made up for this test",
                "candidates": [{"answer": "CAT", "confidence": 0.9}],
            }
        }
        solver = CrypticSolver(client=FakeClient(lambda prompt: reply))

        assert entries(solver.solve(cryptic_puzzle))[0] == "CAT"

    def test_prompt_asks_for_the_wordplay_before_the_answer(self, cryptic_puzzle):
        client = FakeClient(lambda prompt: {})
        CrypticSolver(client=client).solve(cryptic_puzzle)

        prompt = client.calls[0]["messages"][-1]["content"]

        assert 0 < prompt.index('"wordplay"') < prompt.index('"candidates"')


class TestSolverFactory:
    def test_create_solver_standard(self, simple_puzzle, mock_client):
        solver = SolverFactory.create_solver(
            puzzle=simple_puzzle,
            client=mock_client,
            verbose=True
        )
        assert isinstance(solver, CrosswordSolver)
        assert not isinstance(solver, CrypticSolver)
        
    def test_create_solver_cryptic(self, cryptic_puzzle, mock_client):
        solver = SolverFactory.create_solver(
            puzzle=cryptic_puzzle,
            client=mock_client,
            verbose=True
        )
        assert isinstance(solver, CrypticSolver)
        
    def test_is_cryptic_puzzle(self):
        # Test with cryptic indicators
        cryptic_clues = [
            Clue(
                number=1,
                text="Confused about Eastern drink (3)",
                direction=Direction.ACROSS,
                length=3,
                row=0, col=0, answer=None
            ),
            Clue(
                number=2,
                text="Hidden in plain sight (5)",
                direction=Direction.DOWN,
                length=5,
                row=0, col=0, answer=None
            )
        ]
        cryptic_puzzle = CrosswordPuzzle(width=5, height=5, clues=cryptic_clues)
        assert SolverFactory._is_cryptic_puzzle(cryptic_puzzle) is True
        
        # Test without cryptic indicators
        standard_clues = [
            Clue(
                number=1,
                text="Feline pet (3)",
                direction=Direction.ACROSS,
                length=3,
                row=0, col=0, answer=None
            ),
            Clue(
                number=2,
                text="Dairy animal (3)",
                direction=Direction.DOWN,
                length=3,
                row=0, col=0, answer=None
            )
        ]
        standard_puzzle = CrosswordPuzzle(width=5, height=5, clues=standard_clues)
        assert SolverFactory._is_cryptic_puzzle(standard_puzzle) is False

    @pytest.mark.parametrize(
        "name, solver_class",
        [
            ("easy", CrosswordSolver),
            ("medium", CrosswordSolver),
            ("hard", CrosswordSolver),
            ("cryptic", CrypticSolver),
        ],
    )
    def test_detects_the_type_of_each_sample_puzzle(
        self, mock_client, name, solver_class
    ):
        puzzle = load_puzzle(f"data/{name}.json")

        solver = SolverFactory.create_solver(puzzle, client=mock_client)

        assert type(solver) is solver_class

    def test_indicators_only_match_whole_words(self):
        """'background' and 'firstly' aren't the indicators 'back' and 'first'."""
        clues = [
            Clue(number=1, text=text, direction=Direction.ACROSS, length=5, row=row, col=0)
            for row, text in enumerate(["Photo background", "Say firstly"])
        ]
        puzzle = CrosswordPuzzle(width=5, height=5, clues=clues)

        assert SolverFactory._is_cryptic_puzzle(puzzle) is False

    @pytest.mark.parametrize(
        "puzzle_type, solver_class",
        [("standard", CrosswordSolver), ("cryptic", CrypticSolver)],
    )
    def test_puzzle_type_can_be_set(self, mock_client, puzzle_type, solver_class):
        puzzle = load_puzzle("data/hard.json")

        solver = SolverFactory.create_solver(
            puzzle, client=mock_client, puzzle_type=puzzle_type
        )

        assert type(solver) is solver_class

    def test_unknown_puzzle_type_is_rejected(self, simple_puzzle, mock_client):
        with pytest.raises(ValueError):
            SolverFactory.create_solver(
                simple_puzzle, client=mock_client, puzzle_type="sudoku"
            )
