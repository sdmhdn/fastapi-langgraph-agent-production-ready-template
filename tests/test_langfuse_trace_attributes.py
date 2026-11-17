"""Chat traces must carry the user and session in Langfuse's own fields.

Langfuse's LangChain ``CallbackHandler`` fills a trace's user and session only
from the ``langfuse_user_id`` and ``langfuse_session_id`` metadata keys. The
agent only sent ``user_id`` and ``session_id``, which end up as plain metadata,
so traces couldn't be filtered or grouped by user or session.
"""

import asyncio
from types import SimpleNamespace
from typing import (
    Any,
    AsyncIterator,
)

import pytest

import app.core.langgraph.graph as graph_module
from app.core.langgraph.graph import LangGraphAgent
from app.core.observability import langfuse_callback_handler
from app.schemas import Message


class _RecordingGraph:
    """Stand-in for the compiled graph that records the config of each run."""

    def __init__(self) -> None:
        """Start with no recorded configs."""
        self.configs: list[dict] = []

    async def aget_state(self, config: dict) -> SimpleNamespace:
        """Return an empty, idle thread state."""
        return SimpleNamespace(next=(), tasks=[], interrupts=(), values={})

    async def ainvoke(self, input: Any, config: dict) -> dict:
        """Record the config and finish without messages."""
        self.configs.append(config)
        return {"messages": []}

    async def astream(self, input: Any, config: dict, stream_mode: str) -> AsyncIterator[Any]:
        """Record the config and stream nothing."""
        self.configs.append(config)
        for item in ():
            yield item


async def _no_memory_search(user_id: str | None, query: str) -> str:
    return ""


async def _no_memory_add(user_id: str | None, messages: list) -> None:
    return None


async def _run_both_paths(agent: LangGraphAgent, user_id: str | None) -> None:
    messages = [Message(role="user", content="hi")]
    await agent.get_response(messages, "session-1", user_id=user_id)
    async for _ in agent.get_stream_response(messages, "session-1", user_id=user_id):
        pass


@pytest.mark.parametrize(
    ("user_id", "expected"),
    [
        ("42", {"user_id": "42", "session_id": "session-1"}),
        (None, {"session_id": "session-1"}),
    ],
    ids=["signed_in_user", "anonymous"],
)
def test_chat_configs_set_langfuse_trace_attributes(
    monkeypatch: pytest.MonkeyPatch, user_id: str | None, expected: dict
) -> None:
    """Both /chat and /chat/stream pass the user and session the way Langfuse reads them."""
    # Keep long-term memory (mem0, Postgres, embeddings) out of this test.
    monkeypatch.setattr(graph_module.memory_service, "search", _no_memory_search)
    monkeypatch.setattr(graph_module.memory_service, "add", _no_memory_add)
    agent = LangGraphAgent()
    graph = _RecordingGraph()
    monkeypatch.setattr(agent, "_graph", graph)

    asyncio.run(_run_both_paths(agent, user_id))

    assert len(graph.configs) == 2
    for config in graph.configs:
        attributes = langfuse_callback_handler._parse_langfuse_trace_attributes_from_metadata(config["metadata"])
        assert attributes == expected
