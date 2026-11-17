"""Client input limits must not be applied to what the server builds or returns.

``Message`` caps content at 3000 characters and rejects ``<script>`` tags,
which is right for client input. It was also used for model replies, the chat
history and the system prompt, so a long reply (or one showing an HTML
example) turned a successful chat into a 500 and made ``GET /messages`` fail
for that session from then on, and a long system prompt (e.g. many long-term
memories) made every chat request fail.
"""

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)
from pydantic import ValidationError

from app.core.langgraph.graph import LangGraphAgent
from app.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
)
from app.utils import prepare_messages

LONG_REPLY = "word " * 1000  # 5000 characters
HTML_REPLY = "Add it like this:\n<script>console.log('hi')</script>"


@pytest.mark.parametrize(
    "content", ["x" * 3001, "<script>alert(1)</script>", "bad\0byte"], ids=["too_long", "script_tag", "null_byte"]
)
def test_client_input_is_still_validated(content: str) -> None:
    """The request limits are unchanged."""
    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"messages": [{"role": "user", "content": content}]})


@pytest.mark.parametrize("content", [LONG_REPLY, HTML_REPLY], ids=["long_reply", "html_example"])
def test_chat_response_accepts_any_model_reply(content: str) -> None:
    """A reply the model produced is returned as is."""
    response = ChatResponse(messages=[ChatMessage(role="assistant", content=content)])

    assert response.messages[0].content == content


@pytest.mark.parametrize("content", [LONG_REPLY, HTML_REPLY], ids=["long_reply", "html_example"])
def test_chat_history_with_any_model_reply_can_be_read(monkeypatch: pytest.MonkeyPatch, content: str) -> None:
    """GET /messages keeps working after the model gave such a reply."""
    agent = LangGraphAgent()

    async def aget_state(config: dict) -> SimpleNamespace:
        return SimpleNamespace(values={"messages": [HumanMessage(content="hi"), AIMessage(content=content)]})

    monkeypatch.setattr(agent, "_graph", SimpleNamespace(aget_state=aget_state))

    history = asyncio.run(agent.get_chat_history("session"))

    assert [(m.role, m.content) for m in history] == [("user", "hi"), ("assistant", content)]
    assert ChatResponse(messages=history).messages[-1].content == content


def test_long_system_prompt_is_accepted() -> None:
    """A system prompt with a lot of long-term memory still reaches the LLM."""
    system_prompt = "# Memory\n" + "* the user likes long, detailed answers\n" * 200  # ~8000 characters

    prepared = prepare_messages([], system_prompt)

    assert prepared[0].role == "system"
    assert prepared[0].content == system_prompt
