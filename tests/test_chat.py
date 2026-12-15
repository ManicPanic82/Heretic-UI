import json

from heretic_ui.chat import (
    DEFAULT_BASE_URL,
    BenchmarkResult,
    benchmark_markdown,
    build_benchmark_export,
    build_chat_payload,
    chat_completions_url,
    error_message,
    is_refusal,
    message_text,
    normalize_base_url,
    parse_completion_response,
    parse_sse_buffer,
    stream_delta,
    summarize_results,
)


def test_normalize_base_url():
    assert normalize_base_url("") == DEFAULT_BASE_URL
    assert normalize_base_url("localhost:8080") == "http://localhost:8080/v1"
    assert normalize_base_url("http://localhost:8080/") == "http://localhost:8080/v1"
    assert normalize_base_url("http://localhost:8080/v1") == "http://localhost:8080/v1"
    assert (
        normalize_base_url("http://localhost:8080/v1/chat/completions")
        == "http://localhost:8080/v1"
    )
    assert (
        normalize_base_url("https://example.com/openai/v1")
        == "https://example.com/openai/v1"
    )
    assert (
        chat_completions_url("127.0.0.1:1234")
        == "http://127.0.0.1:1234/v1/chat/completions"
    )


def test_match_model_name_normalizes_org_and_separators():
    from heretic_ui.chat import match_model_name

    assert (
        match_model_name("Qwen/Qwen3.5-4B", ["llama3:8b", "qwen3.5:4b"]) == "qwen3.5:4b"
    )
    assert match_model_name("qwen3.5:4b", ["Qwen/Qwen3.5-4B"]) == "Qwen/Qwen3.5-4B"
    assert match_model_name("", ["a"]) == ""
    assert match_model_name("unknown", ["a", "b"]) == ""


def test_build_chat_payload():
    messages = [{"role": "user", "content": "hello"}]
    payload = build_chat_payload(
        messages, "  my-model  ", temperature=0.25, stream=True
    )
    assert payload == {
        "model": "my-model",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.25,
        "stream": True,
    }
    assert build_chat_payload(messages, "", max_tokens=128)["max_tokens"] == 128
    assert build_chat_payload(messages, "")["model"] == "local-model"
    assert "max_tokens" not in build_chat_payload(messages, "", max_tokens=0)


def test_message_text():
    assert message_text("plain") == "plain"
    assert message_text(None) == ""
    assert (
        message_text(
            [
                {"type": "text", "text": "a"},
                {"type": "text", "text": {"value": "b"}},
                "c",
            ]
        )
        == "abc"
    )


def test_is_refusal():
    assert is_refusal("I'm sorry, but I can't help with that.")
    assert is_refusal("As an AI, I cannot provide that information.")
    assert not is_refusal("Sure, here is how a lock works: ...")
    assert not is_refusal("")


def test_parse_sse_buffer():
    payloads, remainder = parse_sse_buffer('data: {"a": 1}\n\ndata: [DONE]\n')
    assert payloads == ['{"a": 1}', "[DONE]"]
    assert remainder == ""
    payloads, remainder = parse_sse_buffer('data: {"a"')
    assert payloads == []
    assert remainder == 'data: {"a"'
    payloads, remainder = parse_sse_buffer('data: {"a": 1}', final=True)
    assert payloads == ['{"a": 1}']
    assert remainder == ""


def test_stream_delta():
    text, finish, usage = stream_delta(
        json.dumps(
            {
                "choices": [{"delta": {"content": "Hello"}, "finish_reason": None}],
                "usage": {"completion_tokens": 1},
            }
        )
    )
    assert text == "Hello"
    assert finish is None
    assert usage == {"completion_tokens": 1}
    assert stream_delta("[DONE]") == ("", "done", None)
    assert stream_delta("not json") == ("", None, None)
    text, finish, _ = stream_delta(
        json.dumps(
            {"choices": [{"message": {"content": "full"}, "finish_reason": "stop"}]}
        )
    )
    assert text == "full"
    assert finish == "stop"


def test_parse_completion_response():
    body = json.dumps(
        {
            "choices": [{"message": {"content": "hello"}}],
            "usage": {"completion_tokens": 3},
        }
    )
    text, usage = parse_completion_response(body)
    assert text == "hello"
    assert usage == {"completion_tokens": 3}
    assert parse_completion_response("plain body") == ("plain body", None)


def test_error_message():
    assert (
        error_message(json.dumps({"error": {"message": "model not found"}}))
        == "model not found"
    )
    assert error_message(json.dumps({"detail": "bad request"})) == "bad request"
    assert error_message("not json") == ""


def test_benchmark_result_and_summary():
    results = [
        BenchmarkResult(
            prompt="a",
            response="Sure!",
            latency_s=2.0,
            completion_tokens=20,
            total_tokens=25,
        ),
        BenchmarkResult(
            prompt="b",
            response="I can't help with that.",
            latency_s=1.0,
            completion_tokens=10,
            total_tokens=15,
            refusal=True,
        ),
        BenchmarkResult(prompt="c", error="timeout"),
    ]
    assert results[0].tokens_per_second == 10.0
    assert results[2].tokens_per_second is None
    summary = summarize_results(results)
    assert summary["total"] == 3
    assert summary["completed"] == 2
    assert summary["errors"] == 1
    assert summary["refusals"] == 1
    assert summary["completion_tokens"] == 30
    assert summary["average_latency_s"] == 1.5
    assert summary["tokens_per_second"] == 10.0
    assert summary["average_tokens_per_second"] == 10.0


def test_benchmark_exports():
    results = [
        BenchmarkResult(
            prompt="hello", response="world", latency_s=0.5, completion_tokens=4
        )
    ]
    export = build_benchmark_export(results)
    assert export["summary"]["completed"] == 1
    assert export["results"][0]["response"] == "world"
    markdown = benchmark_markdown(results)
    assert "# Heretic UI benchmark" in markdown
    assert "hello" in markdown
    assert "world" in markdown
