import json

import pytest

from backend.copilot.sdk.openai_translate import (
    EndpointStreamError,
    StreamTranslator,
    ToolNames,
    _arguments,
    build_chat_request,
    estimate_input_tokens,
    message_from_completion,
)


def _request(payload: dict, max_output_tokens: int | None = 8192) -> dict:
    return build_chat_request(
        payload, model="llama3", names=ToolNames(), max_output_tokens=max_output_tokens
    )


def _events(raw: list[bytes]) -> list[tuple[str, dict]]:
    out = []
    for chunk in raw:
        head, data = chunk.decode().strip().split("\n", 1)
        out.append(
            (head.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        )
    return out


class TestRequest:
    def test_system_text_and_model_are_the_endpoints(self):
        body = _request(
            {
                "model": "claude-sonnet-4-6",
                "system": [{"type": "text", "text": "Be brief."}],
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert body["model"] == "llama3"
        assert body["messages"] == [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
        ]

    def test_tools_and_choice(self):
        body = _request(
            {
                "messages": [{"role": "user", "content": "x"}],
                "tools": [
                    {
                        "name": "mcp__copilot__run",
                        "description": "d",
                        "input_schema": {"type": "object", "properties": {"a": {}}},
                    }
                ],
                "tool_choice": {"type": "any"},
            }
        )
        assert body["tools"][0]["function"]["name"] == "mcp__copilot__run"
        assert body["tools"][0]["function"]["parameters"]["properties"] == {"a": {}}
        assert body["tool_choice"] == "required"

    def test_tool_choice_is_dropped_without_tools(self):
        body = _request({"messages": [], "tool_choice": {"type": "auto"}})
        assert "tool_choice" not in body and "tools" not in body

    def test_tool_call_round_trip_becomes_tool_message(self):
        body = _request(
            {
                "messages": [
                    {"role": "user", "content": "go"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "hm"},
                            {"type": "text", "text": "Running."},
                            {
                                "type": "tool_use",
                                "id": "t1",
                                "name": "Bash",
                                "input": {"c": "ls"},
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "content": [{"type": "text", "text": "a.txt"}],
                            },
                            {"type": "text", "text": "thanks"},
                        ],
                    },
                ]
            }
        )
        roles = [m["role"] for m in body["messages"]]
        assert roles == ["user", "assistant", "tool", "user"]
        call = body["messages"][1]["tool_calls"][0]
        assert call["id"] == "t1" and json.loads(call["function"]["arguments"]) == {
            "c": "ls"
        }
        assert body["messages"][1]["content"] == "Running."
        assert body["messages"][2] == {
            "role": "tool",
            "tool_call_id": "t1",
            "content": "a.txt",
        }

    def test_error_result_is_marked(self):
        body = _request(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "t", "name": "X", "input": {}}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t",
                                "content": "boom",
                                "is_error": True,
                            }
                        ],
                    },
                ]
            }
        )
        assert body["messages"][1]["content"] == "Error: boom"

    def test_unanswered_call_and_orphan_result_are_repaired(self):
        body = _request(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "a", "name": "X", "input": {}}
                        ],
                    },
                    {"role": "user", "content": "never mind"},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "gone",
                                "content": "x",
                            }
                        ],
                    },
                ]
            }
        )
        assert [m["role"] for m in body["messages"]] == ["assistant", "tool", "user"]
        assert body["messages"][1]["tool_call_id"] == "a"

    def test_image_becomes_data_url(self):
        body = _request(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "look"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "AAA",
                                },
                            },
                        ],
                    }
                ]
            }
        )
        parts = body["messages"][0]["content"]
        assert parts[1]["image_url"]["url"] == "data:image/png;base64,AAA"

    def test_awkward_tool_names_round_trip(self):
        names = ToolNames()
        long_name = "mcp__server__" + "x" * 80
        safe = names.outbound(long_name)
        assert len(safe) <= 64 and names.inbound(safe) == long_name
        assert names.outbound("fine_name") == "fine_name"

    def test_max_tokens_is_capped_by_the_endpoint_limit(self):
        assert _request({"messages": [], "max_tokens": 32000})["max_tokens"] == 8192
        assert _request({"messages": [], "max_tokens": 100})["max_tokens"] == 100
        assert (
            _request({"messages": [], "max_tokens": 32000}, None)["max_tokens"] == 32000
        )

    def test_sampling_and_stop_are_passed(self):
        body = _request(
            {
                "messages": [],
                "temperature": 0.2,
                "top_p": 0.9,
                "stop_sequences": ["END"],
            }
        )
        assert (body["temperature"], body["top_p"], body["stop"]) == (0.2, 0.9, ["END"])


class TestCompletion:
    def test_text_and_usage(self):
        msg = message_from_completion(
            {
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            },
            model="llama3",
            names=ToolNames(),
        )
        assert msg["content"] == [{"type": "text", "text": "hello"}]
        assert msg["stop_reason"] == "end_turn"
        assert msg["usage"] == {"input_tokens": 7, "output_tokens": 2}

    def test_tool_call_is_parsed_and_renamed_back(self):
        names = ToolNames()
        long_name = "mcp__s__" + "y" * 80
        safe = names.outbound(long_name)
        msg = message_from_completion(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {"name": safe, "arguments": '{"k": 1}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            model="m",
            names=names,
        )
        assert msg["content"] == [
            {"type": "tool_use", "id": "c1", "name": long_name, "input": {"k": 1}}
        ]
        assert msg["stop_reason"] == "tool_use"

    @staticmethod
    def _call(arguments: str, finish: str | None = None) -> dict:
        choice: dict = {
            "message": {
                "tool_calls": [
                    {"id": "c", "function": {"name": "X", "arguments": arguments}}
                ]
            }
        }
        if finish:
            choice["finish_reason"] = finish
        return {"choices": [choice]}

    def test_bad_arguments_are_refused_not_turned_into_an_empty_call(self):
        with pytest.raises(EndpointStreamError):
            message_from_completion(
                self._call("{oops", "tool_calls"), model="m", names=ToolNames()
            )

    def test_no_argument_calls_stay_valid(self):
        for raw in ("{}", ""):
            msg = message_from_completion(
                self._call(raw, "tool_calls"), model="m", names=ToolNames()
            )
            assert msg["content"][0]["input"] == {}
            assert msg["stop_reason"] == "tool_use"

    def test_a_tool_call_cut_off_by_the_limit_is_dropped_and_reported_as_max_tokens(
        self,
    ):
        msg = message_from_completion(
            self._call('{"command":', "length"), model="m", names=ToolNames()
        )
        assert [b["type"] for b in msg["content"]] == ["text"]
        assert msg["stop_reason"] == "max_tokens"

    def test_length_maps_to_max_tokens(self):
        msg = message_from_completion(
            {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}]},
            model="m",
            names=ToolNames(),
        )
        assert msg["stop_reason"] == "max_tokens"

    def test_empty_reply_still_has_a_block(self):
        msg = message_from_completion(
            {"choices": [{"message": {}}]}, model="m", names=ToolNames()
        )
        assert msg["content"] == [{"type": "text", "text": ""}]


class TestStream:
    def _run(self, chunks: list[dict], names: ToolNames | None = None):
        t = StreamTranslator(model="m", names=names or ToolNames())
        raw = t.start()
        for chunk in chunks:
            raw += t.feed(chunk)
        raw += t.finish()
        return _events(raw)

    def test_text_stream_order_and_usage(self):
        events = self._run(
            [
                {"choices": [{"delta": {"content": "Hel"}}]},
                {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            ]
        )
        assert [e[0] for e in events] == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
        assert (
            "".join(
                e[1]["delta"]["text"] for e in events if e[0] == "content_block_delta"
            )
            == "Hello"
        )
        delta = events[-2][1]
        assert delta["delta"]["stop_reason"] == "end_turn"
        assert delta["usage"] == {"input_tokens": 5, "output_tokens": 2}

    def test_split_tool_call_is_sent_whole_after_text(self):
        events = self._run(
            [
                {"choices": [{"delta": {"content": "ok"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c1",
                                        "function": {
                                            "name": "Bash",
                                            "arguments": '{"c":',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '"ls"}'}}
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            ]
        )
        starts = [e[1] for e in events if e[0] == "content_block_start"]
        assert [s["content_block"]["type"] for s in starts] == ["text", "tool_use"]
        assert [s["index"] for s in starts] == [0, 1]
        tool = starts[1]["content_block"]
        assert (tool["id"], tool["name"]) == ("c1", "Bash")
        args = [
            e[1]["delta"]["partial_json"]
            for e in events
            if e[1].get("delta", {}).get("type") == "input_json_delta"
        ]
        assert json.loads("".join(args)) == {"c": "ls"}
        assert events[-2][1]["delta"]["stop_reason"] == "tool_use"

    def test_interleaved_parallel_calls_stay_in_order(self):
        events = self._run(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "a",
                                        "function": {"name": "A", "arguments": "{"},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 1,
                                        "id": "b",
                                        "function": {"name": "B", "arguments": "{}"},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": "}"}}
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            ]
        )
        starts = [
            e[1]["content_block"] for e in events if e[0] == "content_block_start"
        ]
        assert [s["name"] for s in starts] == ["A", "B"]
        stops = [e[1]["index"] for e in events if e[0] == "content_block_stop"]
        assert stops == [0, 1]

    def test_a_stream_that_ends_without_a_finish_reason_is_an_error(self):
        t = StreamTranslator(model="m", names=ToolNames())
        t.start()
        t.feed({"choices": [{"delta": {"content": "half an ans"}}]})
        with pytest.raises(EndpointStreamError):
            t.finish()

    def test_a_cut_off_tool_call_is_not_sent_as_an_empty_one(self):
        chunks = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "a",
                                    "function": {"name": "A", "arguments": '{"cmd":'},
                                }
                            ]
                        },
                        "finish_reason": "length",
                    }
                ]
            }
        ]
        events = self._run(chunks)
        assert not [
            e
            for e in events
            if e[0] == "content_block_start"
            and e[1]["content_block"]["type"] == "tool_use"
        ]
        delta = next(e for e in events if e[0] == "message_delta")
        assert delta[1]["delta"]["stop_reason"] == "max_tokens"

    def test_malformed_arguments_on_a_finished_call_are_an_error(self):
        t = StreamTranslator(model="m", names=ToolNames())
        t.start()
        t.feed(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "a",
                                    "function": {"name": "A", "arguments": "{x"},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        )
        with pytest.raises(EndpointStreamError):
            t.finish()

    def test_non_text_argument_fragments_are_refused(self):
        for fragment in (0, 12):
            t = StreamTranslator(model="m", names=ToolNames())
            t.start()
            t.feed(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "a",
                                        "function": {
                                            "name": "A",
                                            "arguments": fragment,
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            )
            with pytest.raises(EndpointStreamError):
                t.finish()

    def test_non_text_argument_fragments_keep_a_length_finish(self):
        t = StreamTranslator(model="m", names=ToolNames())
        t.start()
        t.feed(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "a",
                                    "function": {"name": "A", "arguments": 0},
                                }
                            ]
                        },
                        "finish_reason": "length",
                    }
                ]
            }
        )
        events = _events(t.finish())
        delta = next(e for e in events if e[0] == "message_delta")
        assert delta[1]["delta"]["stop_reason"] == "max_tokens"

    def test_empty_stream_emits_one_empty_text_block(self):
        events = self._run([{"choices": [{"delta": {}, "finish_reason": "stop"}]}])
        assert [e[0] for e in events].count("content_block_start") == 1


def test_token_estimate_ignores_image_bytes():
    small = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "data": "A" * 100000},
                    }
                ],
            }
        ]
    }
    assert estimate_input_tokens(small) < 100


def test_non_text_tool_arguments_are_refused():
    assert _arguments({"cmd": "ls"}, "Bash") == {"cmd": "ls"}
    assert _arguments('{"cmd": "ls"}', "Bash") == {"cmd": "ls"}
    assert _arguments("", "Bash") == {}
    assert _arguments(12, "Bash") is None
    assert _arguments(0, "Bash") is None
    assert _arguments(["ls"], "Bash") is None
