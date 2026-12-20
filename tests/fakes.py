"""A stand-in for the Azure OpenAI client, so tests never use the network."""

import json
from types import SimpleNamespace


class FakeClient:
    """
    Replies to chat completions with the result of `reply(user_prompt)`.

    The reply can be a string, something to encode as JSON, or an exception to raise.
    """

    def __init__(self, reply, tokens=(0, 0)):
        self.reply = reply
        self.tokens = tokens  # Prompt and completion tokens for each call
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.reply(kwargs["messages"][-1]["content"])
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        prompt_tokens, completion_tokens = self.tokens
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
            ),
        )


def replies(*items):
    """Return each item in turn, one per call."""
    queue = list(items)
    return lambda prompt: queue.pop(0)
