import json

import httpx
import pytest

from app.llm.client import (
    LLMAPIError,
    LLMClient,
    LLMConnectionError,
    LLMResponseError,
)


@pytest.fixture
def client_factory():
    clients = []

    def create(handler):
        client = LLMClient(
            base_url="http://localhost:11434",
            model="qwen3.5:9b",
            transport=httpx.MockTransport(handler),
        )
        clients.append(client)
        return client

    yield create

    for client in clients:
        client.close()


def test_text_response(client_factory):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:9b",
                "message": {
                    "role": "assistant",
                    "content": "Hello!",
                },
            },
        )

    client = client_factory(handler)
    result = client.chat([{"role": "user", "content": "Hello"}])

    assert result.role == "assistant"
    assert result.content == "Hello!"
    assert result.tool_calls == []


def test_tool_call_response(client_factory):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:9b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "calculate",
                                "arguments": {
                                    "expression": "10 + 5",
                                },
                            },
                        }
                    ],
                },
            },
        )

    client = client_factory(handler)
    result = client.chat(
        [{"role": "user", "content": "Calculate 10 + 5"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Calculate an expression.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {"type": "string"},
                        },
                        "required": ["expression"],
                    },
                },
            }
        ],
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "calculate"
    assert result.tool_calls[0].function.arguments == {"expression": "10 + 5"}


def test_request_payload(client_factory):
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))

        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Done",
                },
            },
        )

    client = client_factory(handler)

    client.chat(
        [{"role": "user", "content": "Hello"}],
        tools=[{"type": "function", "function": {"name": "calculate"}}],
    )

    assert captured["model"] == "qwen3.5:9b"
    assert captured["stream"] is False
    assert captured["tools"][0]["function"]["name"] == "calculate"
    assert "format" not in captured


def test_empty_messages_are_rejected(client_factory):
    client = client_factory(lambda request: httpx.Response(200, json={}))

    with pytest.raises(ValueError):
        client.chat([])


def test_http_error(client_factory):
    def handler(request):
        return httpx.Response(500, text="Internal Server Error")

    client = client_factory(handler)

    with pytest.raises(LLMAPIError):
        client.chat([{"role": "user", "content": "Hello"}])


def test_connection_error(client_factory):
    def handler(request):
        raise httpx.ConnectError("Connection refused")

    client = client_factory(handler)

    with pytest.raises(LLMConnectionError):
        client.chat([{"role": "user", "content": "Hello"}])


def test_invalid_response(client_factory):
    def handler(request):
        return httpx.Response(
            200,
            json={"unexpected": "response"},
        )

    client = client_factory(handler)

    with pytest.raises(LLMResponseError):
        client.chat([{"role": "user", "content": "Hello"}])
