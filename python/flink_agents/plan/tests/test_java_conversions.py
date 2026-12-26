################################################################################
#  Licensed to the Apache Software Foundation (ASF) under one
#  or more contributor license agreements.  See the NOTICE file
#  distributed with this work for additional information
#  regarding copyright ownership.  The ASF licenses this file
#  to you under the Apache License, Version 2.0 (the
#  "License"); you may not use this file except in compliance
#  with the License.  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
# limitations under the License.
#################################################################################
"""Tests for materializing pemja bridge containers in Java conversions."""

import json
from typing import Any

from flink_agents.api.chat_message import (
    ChatMessage,
    MessageRole,
    ReasoningBlock,
    TextBlock,
    ToolCallBlock,
)
from flink_agents.api.tools import ToolResponse
from flink_agents.plan.function import JavaFunction
from flink_agents.plan.resource.java.conversions import (
    _to_native,
    from_java_chat_message,
    from_java_chat_result,
    from_java_document,
)
from flink_agents.plan.tools.function_tool import FunctionTool


class _PyJDict:
    """Mimics pemja.PyJDict: mapping-like, but not a ``dict`` subclass.

    In particular ``get`` accepts only the key, like pemja's bound method
    (``flat.get("description", "")`` raises "Invalid number of arguments").
    """

    def __init__(self, data: dict[Any, Any]) -> None:
        self._data = dict(data)

    def items(self) -> list[tuple[Any, Any]]:
        return list(self._data.items())

    def keys(self) -> list[Any]:
        return list(self._data)

    def get(self, key: Any) -> Any:
        return self._data[key]

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __iter__(self) -> Any:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PyJDict) and self._data == other._data

    def __repr__(self) -> str:
        return f"_PyJDict({self._data!r})"


class _PyJList:
    """Mimics pemja.PyJList: sequence-like, but not a ``list`` subclass."""

    def __init__(self, data: list[Any]) -> None:
        self._data = list(data)

    def __getitem__(self, index: Any) -> Any:
        return self._data[index]

    def __iter__(self) -> Any:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PyJList) and self._data == other._data

    def __repr__(self) -> str:
        return f"_PyJList({self._data!r})"


def test_to_native_passes_scalars_through_unchanged() -> None:
    for value in [None, True, False, 0, 42, 3.5, "text", b"bytes"]:
        result = _to_native(value)
        assert result == value
        assert type(result) is type(value)


def test_to_native_copies_plain_dict_and_list() -> None:
    source = {"a": 1, "b": {"c": [1, 2, {"d": "x"}]}}
    result = _to_native(source)

    assert result == source
    assert type(result) is dict
    assert type(result["b"]) is dict
    assert type(result["b"]["c"]) is list
    assert type(result["b"]["c"][2]) is dict
    # Materialized containers are fresh objects, not aliases of the input.
    assert result is not source
    assert result["b"] is not source["b"]


def test_to_native_materializes_pemja_dict_recursively() -> None:
    source = _PyJDict(
        {
            "role": "assistant",
            "nested": _PyJDict({"tags": _PyJList(["a", "b"])}),
            "blocks": _PyJList([_PyJDict({"type": "text", "text": "hi"})]),
        }
    )

    result = _to_native(source)

    assert type(result) is dict
    assert result == {
        "role": "assistant",
        "nested": {"tags": ["a", "b"]},
        "blocks": [{"type": "text", "text": "hi"}],
    }
    assert type(result["nested"]) is dict
    assert type(result["nested"]["tags"]) is list
    assert type(result["blocks"]) is list
    assert type(result["blocks"][0]) is dict


def test_to_native_materializes_pemja_list_recursively() -> None:
    source = _PyJList(
        [
            _PyJDict({"id": 1, "children": _PyJList([_PyJDict({"id": 2})])}),
            _PyJList([1, 2, 3]),
        ]
    )

    result = _to_native(source)

    assert type(result) is list
    assert result == [{"id": 1, "children": [{"id": 2}]}, [1, 2, 3]]
    assert type(result[0]) is dict
    assert type(result[0]["children"]) is list
    assert type(result[0]["children"][0]) is dict
    assert type(result[1]) is list


def test_to_native_stringifies_mapping_keys() -> None:
    assert _to_native({1: "one"}) == {"1": "one"}
    assert _to_native(_PyJDict({2: "two"})) == {"2": "two"}


def test_to_native_leaves_opaque_objects_alone() -> None:
    sentinel = object()
    assert _to_native(sentinel) is sentinel


class _JavaMessage:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def toMap(self) -> Any:
        return self._payload


def test_from_java_chat_message_materializes_pemja_containers() -> None:
    payload = _PyJDict(
        {
            "role": "assistant",
            "blocks": _PyJList(
                [
                    _PyJDict({"type": "text", "text": "hello"}),
                    _PyJDict({"type": "reasoning", "text": "thinking"}),
                    _PyJDict(
                        {
                            "type": "tool_call",
                            "call_id": "call-1",
                            "name": "lookup",
                            "input": _PyJDict({"q": "flink"}),
                        }
                    ),
                ]
            ),
            "metadata": _PyJDict(
                {
                    "provider": "local",
                    "nested": _PyJDict({"scores": _PyJList([1, 2])}),
                }
            ),
        }
    )

    message = from_java_chat_message(_JavaMessage(payload))

    assert isinstance(message, ChatMessage)
    assert message.role is MessageRole.ASSISTANT
    assert message.text == "hello"
    assert [type(block) for block in message.blocks] == [
        TextBlock,
        ReasoningBlock,
        ToolCallBlock,
    ]
    assert message.blocks[2].input == {"q": "flink"}
    assert type(message.metadata) is dict
    assert message.metadata == {
        "provider": "local",
        "nested": {"scores": [1, 2]},
    }
    assert type(message.metadata["nested"]) is dict
    assert type(message.metadata["nested"]["scores"]) is list


def test_from_java_chat_result_materializes_pemja_containers() -> None:
    class _JavaResponse:
        def toMap(self) -> Any:
            return _PyJDict(
                {
                    "message": _PyJDict(
                        {
                            "role": "assistant",
                            "blocks": _PyJList(
                                [_PyJDict({"type": "text", "text": "answer"})]
                            ),
                            "metadata": _PyJDict({"turn": 1}),
                        }
                    ),
                    "response_id": "resp-1",
                    "usage": _PyJDict(
                        {
                            "prompt_tokens": 3,
                            "completion_tokens": 5,
                            "prompt_token_details": _PyJDict({"cached": 1}),
                        }
                    ),
                    "finish_reason": "stop",
                    "metadata": _PyJDict(
                        {"opaque": _PyJList([_PyJDict({"k": "v"})])}
                    ),
                }
            )

    result = from_java_chat_result(_JavaResponse())

    assert result.text == "answer"
    assert result.response_id == "resp-1"
    assert result.finish_reason == "stop"
    assert result.usage.prompt_tokens == 3
    assert result.usage.completion_tokens == 5
    assert result.usage.prompt_token_details == {"cached": 1}
    assert type(result.metadata) is dict
    assert result.metadata == {"opaque": [{"k": "v"}]}
    assert type(result.metadata["opaque"]) is list
    assert type(result.metadata["opaque"][0]) is dict


_DEFAULT_METADATA = object()


class _JavaDocument:
    def __init__(
        self,
        *,
        metadata: Any = _DEFAULT_METADATA,
        score: Any = None,
        embedding: Any = None,
    ) -> None:
        self._metadata = (
            {
                "source": "handbook",
                "tags": _PyJList(["rag", "opensearch"]),
                "details": _PyJDict({"page": 7}),
            }
            if metadata is _DEFAULT_METADATA
            else metadata
        )
        self._score = score
        self._embedding = embedding

    def getContent(self) -> str:
        return "Flink Agents documentation"

    def getId(self) -> str:
        return "doc-1"

    def getMetadata(self) -> Any:
        return self._metadata

    def getScore(self) -> Any:
        return self._score

    def getEmbedding(self) -> Any:
        return self._embedding


def test_from_java_document_materializes_pemja_containers() -> None:
    document = from_java_document(
        _JavaDocument(
            score=0.75,
            embedding=_PyJList([0.1, 0.2, 0.3]),
        )
    )

    assert document.id == "doc-1"
    assert document.content == "Flink Agents documentation"
    assert document.score == 0.75
    assert document.embedding == [0.1, 0.2, 0.3]
    assert type(document.metadata) is dict
    assert document.metadata == {
        "source": "handbook",
        "tags": ["rag", "opensearch"],
        "details": {"page": 7},
    }
    assert type(document.metadata["tags"]) is list
    assert type(document.metadata["details"]) is dict


def test_from_java_document_defaults_missing_metadata_to_empty_dict() -> None:
    empty = from_java_document(_JavaDocument(metadata=None, score=None))

    assert empty.metadata == {}
    assert type(empty.metadata) is dict
    assert empty.score is None
    assert empty.embedding is None


# ---- bridge entry points that previously broke on pemja containers ----------


def _java_func() -> JavaFunction:
    return JavaFunction(
        qualname="com.example.Tools",
        method_name="add",
        parameter_types=["int", "int"],
    )


def test_java_function_tool_metadata_materializes_pemja_map() -> None:
    class _Adapter:
        def __init__(self) -> None:
            self.result: Any = None

        def getJavaToolMetadata(
            self,
            qualname: str,
            method_name: str,
            parameter_types: list[str],
            injected_args: list[str],
        ) -> Any:
            return _PyJDict(
                {
                    "name": "add",
                    "description": "Add two ints.",
                    "inputSchema": json.dumps(
                        {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        }
                    ),
                    "injectedArgs": json.dumps(
                        {
                            "tenant_id": {
                                "source": "config",
                                "key": "tenant.id",
                            }
                        }
                    ),
                }
            )

        def invokeJavaTool(
            self,
            qualname: str,
            method_name: str,
            parameter_types: list[str],
            kwargs: dict[str, Any],
        ) -> Any:
            return _PyJDict(
                {
                    "__flink_agents_tool_result__": "response",
                    "blocks": _PyJList(
                        [
                            _PyJDict(
                                {
                                    "type": "text",
                                    "text": str(kwargs["a"] + kwargs["b"]),
                                }
                            )
                        ]
                    ),
                    "success": True,
                    "error": None,
                    "execution_time_ms": 7,
                    "tool_name": "add",
                    "metadata": _PyJDict({"nested": _PyJList([1, 2])}),
                }
            )

    adapter = _Adapter()
    tool = FunctionTool(func=_java_func())
    tool.set_java_resource_adapter(adapter)

    assert tool.metadata is not None
    assert tool.metadata.description == "Add two ints."
    assert set(tool.metadata.args_schema["properties"]) == {"a", "b"}
    assert "tenant_id" in tool.injected_args

    result = tool.call(a=1, b=2)

    assert result.is_success()
    assert result.get_text() == "3"
    assert result.blocks == ToolResponse.text("3").blocks
    assert result.execution_time_ms == 7
    assert result.tool_name == "add"
    assert type(result.metadata) is dict
    assert result.metadata == {"nested": [1, 2]}
