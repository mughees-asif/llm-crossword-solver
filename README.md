# LLM Crossword Solver

Solves standard and cryptic crosswords with a large language model on Azure OpenAI. The model suggests answers for each clue, and a search picks the set that fits together best. Letters from crossing answers then help the model with the clues it missed.

The solver never sees the answer key. If a puzzle file includes answers, they are only used to score the finished grid.

## Setup

You need Python and a chat model deployed on Azure OpenAI. The tests have been run on Python 3.13.

1. Clone this repository:

   ```bash
   git clone https://github.com/mughees-asif/llm-crossword-solver.git
   cd llm-crossword-solver
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy the example settings, then fill in your Azure OpenAI details in `.env`:

   ```bash
   cp .env.example .env
   ```

   | Setting | Value |
   |---|---|
   | `OPENAI_API_VERSION` | The Azure OpenAI API version |
   | `AZURE_OPENAI_ENDPOINT` | Your resource's endpoint |
   | `AZURE_OPENAI_API_KEY` | Your API key |
   | `AZURE_OPENAI_DEPLOYMENT` | The name of your model deployment (default: `gpt-4o`) |

   The deployment must support JSON mode. Azure retires older models over time, so check that yours is still available.

## Usage

### Solve one puzzle

```bash
python main.py --puzzle data/hard.json --verbose
```

### Benchmark several puzzles

With no arguments, this runs the four sample puzzles. You can also give it files or folders of `.json` and `.puz` puzzles:

```bash
python run_all_puzzles.py
python run_all_puzzles.py my_puzzles/ --cache --output results.json
```

The summary shows, for each puzzle:

- **Letters right:** the share of cells with the correct letter
- **Clues right:** the share of clues with every letter correct
- **Answer suggested:** the share of clues where the model suggested the correct answer, even if the search didn't choose it
- **Calls, tokens and time:** what the run used, not counting cached replies

If "Answer suggested" is much higher than "Clues right", the search is choosing badly. If both are low, the model or the prompts need work.

### Options

Both scripts accept these:

| Option | Effect |
|---|---|
| `--model` | The Azure deployment to use |
| `--type` | `standard`, `cryptic`, or `auto` to detect it from the clues (default) |
| `--rounds` | How many times to ask again about unsolved clues (default: 3, or 0 to turn this off) |
| `--cache` | Save the model's replies in `.cache/llm` and reuse them for repeated questions |
| `--verbose` | Show the suggested answers and each step |

Leave out `--cache` when you want to see how much results vary between runs.

## How it works

1. **Choose a solver.** Puzzles with long clues, or with many wordplay words such as "confused" or "we hear", are treated as cryptic. This is a rule of thumb, so set `--type` if it guesses wrong.
2. **Ask for answers.** Clues are sent in batches of five, up to four batches at a time. The model gives up to four answers per clue, each with a confidence. For cryptic clues, it works out the definition and wordplay first.
3. **Clean up the answers.** Spaces and punctuation are removed, so "Dog's dinner" becomes `DOGSDINNER`. Answers of the wrong length are dropped.
4. **Fill the grid.** The search finds the answers that agree where they cross and have the highest total confidence. A clue with no good answer is left out, so the rest of the grid can still be filled.
5. **Ask again.** For clues still in doubt, the model is asked again with the letters from crossing answers, such as `C_T`. The whole grid is then filled again, so a better set of answers can replace an earlier mistake. This repeats until there is nothing new to ask, or the `--rounds` limit is reached.

## Results

There are no published results yet for this version. Earlier figures were removed because the old search checked its grid against the answer key.

Run `python run_all_puzzles.py` to measure your own deployment. Four puzzles are too few to compare models or prompts reliably, so use a larger set for that.

## Puzzle files

Puzzles can be `.puz` files or JSON files like this:

```json
{
  "width": 5,
  "height": 5,
  "clues": [
    {
      "number": 1,
      "text": "Feline friend",
      "direction": "across",
      "length": 3,
      "row": 0,
      "col": 0,
      "answer": "CAT"
    }
  ]
}
```

Rows and columns start at 0. `answer` is optional, but a puzzle without any answers can't be scored.

The sample puzzles in `data/` are below. The clues in `hard.json` and `cryptic.json` were written for this project.

| File | Grid | Clues | Type |
|---|---|---|---|
| `easy.json` | 5x5 | 3 | Standard |
| `medium.json` | 7x7 | 5 | Standard |
| `hard.json` | 13x13 | 24 | Standard |
| `cryptic.json` | 15x15 | 30 | Cryptic |

## Project structure

```
├── main.py                       # Solves one puzzle
├── run_all_puzzles.py            # Benchmarks several puzzles
├── data/                         # Sample puzzles
├── src/
│   ├── evaluation.py             # Scores a grid against the answer key
│   ├── crossword/
│   │   ├── crossword.py          # The puzzle and its grid
│   │   ├── create.py             # Creates puzzle files
│   │   ├── download.py           # Downloads Guardian crosswords as .puz files
│   │   ├── exceptions/
│   │   └── solvers/
│   │       ├── solver.py         # Standard solver and the steps above
│   │       ├── cryptic_solver.py # Prompts for cryptic clues
│   │       ├── solver_factory.py # Chooses the solver
│   │       ├── llm.py            # Model calls, retries, caching and reply parsing
│   │       └── search.py         # Chooses answers that fit together
│   └── utils/                    # Data types and puzzle loading
└── tests/
```

## Tests

```bash
pytest
```

The tests use a synthetic model, so they need no API key or network access.

## Ideas for later

- Ask for several independent replies per clue and favour answers that keep coming up
- Check simple wordplay, such as anagrams and hidden words, in code
- Let a person fill in or correct answers between rounds

## License

[MIT](LICENSE)
