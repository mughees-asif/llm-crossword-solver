import httpx
import openai
import pytest

from src.crossword.solvers.llm import (
    Candidate,
    JsonLLM,
    LLMError,
    default_model,
    normalise_answer,
    parse_candidates,
)
from src.utils.types import Clue, Direction
from tests.fakes import FakeClient, replies

REQUEST = httpx.Request("POST", "https://example.test")


def make_clue(length):
    return Clue(
        number=1, text="Clue", direction=Direction.ACROSS, length=length, row=0, col=0
    )


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("OEDIPUS REX", "OEDIPUSREX"),
        ("Dog's dinner", "DOGSDINNER"),
        ("loose-leaf", "LOOSELEAF"),
        (" cat ", "CAT"),
        ("Café", "CAFE"),
    ],
)
def test_normalise_answer(raw, expected):
    assert normalise_answer(raw) == expected


def test_parse_keeps_answers_that_fit_once_normalised():
    reply = {"1": [{"answer": "Oedipus Rex", "confidence": 0.9}, {"answer": "HAMLET"}]}

    assert parse_candidates(reply, [make_clue(10)]) == {
        0: [Candidate(answer="OEDIPUSREX", confidence=0.9)]
    }


def test_parse_keeps_the_first_of_repeated_answers():
    reply = {
        "1": [
            {"answer": "CAT", "confidence": 0.9},
            {"answer": "cat", "confidence": 0.2},
        ]
    }

    assert parse_candidates(reply, [make_clue(3)]) == {
        0: [Candidate(answer="CAT", confidence=0.9)]
    }


def test_parse_ranks_plain_answers_by_order():
    first, second = parse_candidates({"1": ["CAT", "PET"]}, [make_clue(3)])[0]

    assert (first.answer, second.answer) == ("CAT", "PET")
    assert first.confidence > second.confidence


def test_parse_accepts_a_single_string():
    assert [c.answer for c in parse_candidates({"1": "cat"}, [make_clue(3)])[0]] == [
        "CAT"
    ]


@pytest.mark.parametrize(
    "confidence, expected", [(90, 1.0), (-1, 0.0), ("high", 0.5), (None, 0.5)]
)
def test_parse_tolerates_odd_confidence_values(confidence, expected):
    reply = {"1": [{"answer": "CAT", "confidence": confidence}]}

    assert parse_candidates(reply, [make_clue(3)])[0][0].confidence == expected


def test_parse_gives_no_candidates_for_missing_or_malformed_entries():
    clues = [make_clue(3), make_clue(3)]

    assert parse_candidates({"1": [None, 7, {}]}, clues) == {0: [], 1: []}


def make_llm(client):
    return JsonLLM(client, model="test-model", max_retries=3, retry_delay=0)


def test_ask_retries_after_a_connection_error():
    client = FakeClient(
        replies(openai.APIConnectionError(request=REQUEST), {"1": ["CAT"]})
    )

    assert make_llm(client).ask("system", "user") == {"1": ["CAT"]}
    assert len(client.calls) == 2


@pytest.mark.parametrize("bad_reply", ["not json", "[1, 2]"])
def test_ask_retries_after_an_unusable_reply(bad_reply):
    client = FakeClient(replies(bad_reply, {"1": ["CAT"]}))

    assert make_llm(client).ask("system", "user") == {"1": ["CAT"]}


def test_ask_gives_up_after_max_retries():
    client = FakeClient(lambda prompt: "not json")

    with pytest.raises(LLMError):
        make_llm(client).ask("system", "user")
    assert len(client.calls) == 3


def test_ask_does_not_retry_a_bad_api_key():
    error = openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=REQUEST), body=None
    )
    client = FakeClient(lambda prompt: error)

    with pytest.raises(openai.AuthenticationError):
        make_llm(client).ask("system", "user")
    assert len(client.calls) == 1


def test_ask_does_not_set_a_temperature():
    """Some reasoning models reject the parameter."""
    client = FakeClient(lambda prompt: {})

    make_llm(client).ask("system", "user")

    assert "temperature" not in client.calls[0]


def test_default_model_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "my-deployment")
    assert default_model() == "my-deployment"

    monkeypatch.delenv("AZURE_OPENAI_DEPLOYMENT")
    assert default_model() == "gpt-4o"


def test_counts_calls_and_tokens_including_failed_attempts():
    client = FakeClient(replies("not json", {"1": ["CAT"]}), tokens=(7, 3))
    llm = make_llm(client)

    llm.ask("system", "user")

    assert (llm.usage.calls, llm.usage.tokens) == (2, 20)


def test_cached_replies_do_not_call_the_model_again(tmp_path):
    client = FakeClient(lambda prompt: {"1": [prompt]})

    def ask(user_prompt, model="test-model"):
        llm = JsonLLM(client, model=model, cache_dir=tmp_path / "cache")
        return llm.ask("system", user_prompt)

    assert ask("first") == ask("first") == {"1": ["first"]}
    assert len(client.calls) == 1

    # A different prompt or model is a different question
    assert ask("second") == {"1": ["second"]}
    ask("first", model="other-model")
    assert len(client.calls) == 3


def test_unusable_replies_are_not_cached(tmp_path):
    client = FakeClient(replies("not json", {"1": ["CAT"]}))

    def ask():
        return JsonLLM(client, "test-model", max_retries=1, cache_dir=tmp_path).ask(
            "system", "user"
        )

    with pytest.raises(LLMError):
        ask()
    assert ask() == {"1": ["CAT"]}
