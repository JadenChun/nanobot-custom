import base64
import json
import struct
import zlib
from collections.abc import Iterator

import pytest
from tiktoken import Encoding, load

from kohaku.utils import helpers
from kohaku.utils.helpers import (
    count_text_tokens,
    estimate_message_tokens,
    estimate_prompt_tokens,
    estimate_prompt_tokens_chain,
    truncate_text_to_tokens,
)


class _NoCounterProvider:
    pass


class _BrokenCounterProvider:
    def estimate_prompt_tokens(self, messages, tools=None, model=None):
        raise RuntimeError("counter unavailable")


def _inline_image_data_uri() -> str:
    ihdr_data = struct.pack(">IIBBBBB", 1024, 1024, 8, 2, 0, 0, 0)
    ihdr = (
        struct.pack(">I", len(ihdr_data))
        + b"IHDR"
        + ihdr_data
        + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data))
    )
    payload = b"\x89PNG\r\n\x1a\n" + ihdr + b"\x00" * 1_000_000
    return "data:image/png;base64," + base64.b64encode(payload).decode()


@pytest.fixture(autouse=True)
def isolated_token_caches() -> Iterator[None]:
    """Neither real nor synthetic encodings may leak between these unit tests."""
    # Tests replace the loader fault seam before fixture teardown.
    clear_encoding = helpers._get_token_encoding.cache_clear
    clear_tools = helpers._TOOLS_TOKEN_CACHE.clear
    clear_encoding()
    clear_tools()
    try:
        yield
    finally:
        clear_encoding()
        clear_tools()


@pytest.fixture
def unit_encoding(monkeypatch: pytest.MonkeyPatch) -> Encoding:
    """Exercise real BPE offline; this vocabulary is not model-specific cl100k_base."""
    def refuse_asset_read(blobpath: str, expected_hash: str | None = None) -> bytes:
        raise AssertionError("unit token counter must not load external encoding assets")

    monkeypatch.setattr(load, "read_file_cached", refuse_asset_read)
    ranks = {bytes([value]): value for value in range(256)}
    character = "你".encode("utf-8")
    ranks[character[:2]] = 256
    ranks[character] = 257
    encoding = Encoding(
        name="nanobot-offline-unit-bpe", pat_str=r"[\s\S]+",
        mergeable_ranks=ranks, special_tokens={},
    )

    def get_encoding(name: str) -> Encoding:
        assert name in {"cl100k_base", "o200k_base"}
        return encoding

    monkeypatch.setattr(helpers.tiktoken, "get_encoding", get_encoding)
    return encoding


def test_estimate_prompt_tokens_chain_falls_back_without_provider_counter(
    unit_encoding: Encoding,
) -> None:
    tokens, source = estimate_prompt_tokens_chain(
        _NoCounterProvider(),
        "gpt-4o",
        [{"role": "user", "content": "hello"}],
    )

    assert tokens > 0
    assert source == "tiktoken"


def test_estimate_prompt_tokens_chain_falls_back_when_provider_counter_fails(
    unit_encoding: Encoding,
) -> None:
    tokens, source = estimate_prompt_tokens_chain(
        _BrokenCounterProvider(),
        "gpt-4o",
        [{"role": "user", "content": "hello"}],
    )

    assert tokens > 0
    assert source == "tiktoken"


def test_estimate_prompt_tokens_uses_conservative_fallback_when_tiktoken_fails(
    monkeypatch,
    unit_encoding: Encoding,
) -> None:
    monkeypatch.setattr(
        helpers,
        "_get_token_encoding",
        lambda _name="cl100k_base": (_ for _ in ()).throw(
            RuntimeError("encoding unavailable")
        ),
    )

    content = "hello world! " * 200
    messages = [{"role": "user", "content": content}]
    tokens = estimate_prompt_tokens(messages)
    chain_tokens, source = estimate_prompt_tokens_chain(
        _NoCounterProvider(),
        "gpt-4o",
        messages,
    )

    expected_fallback = max(1, (len(content.encode("utf-8")) + 3) // 4) + 4
    assert tokens == expected_fallback
    assert chain_tokens == tokens
    assert source == "heuristic"


@pytest.mark.parametrize("text", ["hello", "你" * 1_000, "🙂你", "line\n你"])
def test_unit_encoding_is_real_bpe_without_external_assets(
    unit_encoding: Encoding, text: str,
) -> None:
    encoded = unit_encoding.encode(text)
    assert unit_encoding.decode(encoded) == text
    assert 0 < len(encoded) <= len(text.encode("utf-8"))
    if "你" in text:
        assert len(encoded) < len(text.encode("utf-8"))
    messages = [{"role": "user", "content": text}]
    tokens, source = estimate_prompt_tokens_chain(_NoCounterProvider(), "gpt-4o", messages)
    assert tokens == len(encoded) + 4
    assert source == "tiktoken"


def test_estimate_message_tokens_uses_utf8_byte_fallback(monkeypatch) -> None:
    monkeypatch.setattr(
        helpers,
        "_get_token_encoding",
        lambda _name="cl100k_base": (_ for _ in ()).throw(
            RuntimeError("encoding unavailable")
        ),
    )
    content = "🙂你" * 100

    assert estimate_message_tokens({"role": "user", "content": content}) == (
        (len(content.encode("utf-8")) + 3) // 4 + 4
    )


def test_truncate_text_to_tokens_uses_utf8_byte_budget_fallback(monkeypatch) -> None:
    monkeypatch.setattr(
        helpers,
        "_get_token_encoding",
        lambda _name="cl100k_base": (_ for _ in ()).throw(
            RuntimeError("encoding unavailable")
        ),
    )

    result = truncate_text_to_tokens("🙂你" * 100, 40)

    assert result.endswith("\n... (truncated)")
    assert len(result.encode("utf-8")) <= 40


def test_estimate_prompt_tokens_caches_tools_encoding(monkeypatch) -> None:
    helpers._get_token_encoding.cache_clear()
    helpers._TOOLS_TOKEN_CACHE.clear()

    class FakeEncoding:
        def __init__(self) -> None:
            self.encoded: list[str] = []

        def encode(self, text: str) -> list[int]:
            self.encoded.append(text)
            return list(range(max(1, len(text) // 4)))

    fake_encoding = FakeEncoding()
    get_encoding_calls = 0

    def fake_get_encoding(name: str) -> FakeEncoding:
        nonlocal get_encoding_calls
        assert name == "cl100k_base"
        get_encoding_calls += 1
        return fake_encoding

    monkeypatch.setattr(helpers.tiktoken, "get_encoding", fake_get_encoding)
    tools = [{"type": "function", "function": {"name": "demo", "description": "cached"}}]
    messages = [{"role": "user", "content": "hello"}]

    first = estimate_prompt_tokens(messages, tools)
    second = estimate_prompt_tokens(messages, tools)

    assert first == second
    assert get_encoding_calls == 1
    rendered_tools = "\n" + json.dumps(tools, ensure_ascii=False)
    assert fake_encoding.encoded.count(rendered_tools) == 1


def test_prompt_chain_uses_known_encoding_and_labels_unknown_alias_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names: list[str] = []

    class FakeEncoding:
        def encode(self, text: str) -> list[int]:
            return list(range(max(1, len(text) // 4)))

    def get_encoding(name: str) -> FakeEncoding:
        names.append(name)
        return FakeEncoding()

    monkeypatch.setattr(helpers.tiktoken, "get_encoding", get_encoding)
    message = [{"role": "user", "content": "selected tokenizer"}]
    known_count, known_source = estimate_prompt_tokens_chain(
        _NoCounterProvider(), "gpt-4o", message,
    )
    dated_count, dated_source = estimate_prompt_tokens_chain(
        _NoCounterProvider(), "gpt-4o-2024-08-06", message,
    )
    unknown_count, unknown_source = estimate_prompt_tokens_chain(
        _NoCounterProvider(), "gpt-4o-FAKE", message,
    )

    assert names == ["o200k_base", "cl100k_base"]
    assert known_count > 0
    assert known_source == "tiktoken"
    assert dated_count > 0
    assert dated_source == "tiktoken"
    assert unknown_count == max(1, len("selected tokenizer") // 4) + 4
    assert unknown_source == "tiktoken_compatibility"


def test_provider_owned_routing_prefixes_are_narrowly_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names: list[str] = []

    class FakeEncoding:
        def encode(self, text: str) -> list[int]:
            return list(range(max(1, len(text) // 4)))

    def get_encoding(name: str) -> FakeEncoding:
        names.append(name)
        return FakeEncoding()

    class _NamedProvider:
        def __init__(self, provider_name: str) -> None:
            self.provider_name = provider_name

    monkeypatch.setattr(helpers.tiktoken, "get_encoding", get_encoding)
    messages = [{"role": "user", "content": "routed model"}]
    codex_count, codex_source = estimate_prompt_tokens_chain(
        _NamedProvider("openai_codex"),
        "openai-codex/gpt-5.6-sol",
        messages,
    )
    copilot_count, copilot_source = estimate_prompt_tokens_chain(
        _NamedProvider("github_copilot"),
        "github-copilot/gpt-4.1",
        messages,
    )
    unowned_count, unowned_source = estimate_prompt_tokens_chain(
        _NamedProvider("openai"),
        "openai-codex/gpt-5.6-sol",
        messages,
    )

    assert names == ["o200k_base", "cl100k_base"]
    assert codex_count > 0 and codex_source == "tiktoken"
    assert copilot_count > 0 and copilot_source == "tiktoken"
    assert unowned_count == max(1, len("routed model") // 4) + 4
    assert unowned_source == "tiktoken_compatibility"


def test_estimate_prompt_tokens_recomputes_when_tool_items_change(monkeypatch) -> None:
    helpers._get_token_encoding.cache_clear()
    helpers._TOOLS_TOKEN_CACHE.clear()

    class FakeEncoding:
        def __init__(self) -> None:
            self.encoded: list[str] = []

        def encode(self, text: str) -> list[int]:
            self.encoded.append(text)
            return list(range(max(1, len(text) // 4)))

    fake_encoding = FakeEncoding()
    monkeypatch.setattr(helpers.tiktoken, "get_encoding", lambda _name: fake_encoding)

    tools = [{"type": "function", "function": {"name": "before"}}]
    messages = [{"role": "user", "content": "hello"}]
    estimate_prompt_tokens(messages, tools)

    tools[0] = {"type": "function", "function": {"name": "after"}}
    estimate_prompt_tokens(messages, tools)

    before_tools = "\n" + json.dumps(
        [{"type": "function", "function": {"name": "before"}}], ensure_ascii=False
    )
    after_tools = "\n" + json.dumps(tools, ensure_ascii=False)
    assert before_tools in fake_encoding.encoded
    assert after_tools in fake_encoding.encoded


def test_estimate_prompt_tokens_counts_images_as_bounded_vision_tokens(
    unit_encoding: Encoding,
) -> None:
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "compare"},
            {"type": "image_url", "image_url": {"url": _inline_image_data_uri()}},
        ],
    }

    tokens, source = estimate_prompt_tokens_chain(
        _NoCounterProvider(), "gpt-4o", [message],
    )

    assert source == "tiktoken"
    assert 1_300 <= tokens < 5_000
    assert estimate_message_tokens(message) < 5_000


def test_estimate_prompt_tokens_does_not_count_image_payload_as_text(
    unit_encoding: Encoding,
) -> None:
    image = _inline_image_data_uri()
    text_only = estimate_prompt_tokens([{"role": "user", "content": image}])
    with_image = estimate_prompt_tokens([{
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": image}}],
    }])

    assert with_image < 5_000
    assert with_image < text_only // 100


def test_module_local_setup_does_not_replay_other_test_caches() -> None:
    assert helpers._get_token_encoding.cache_info().currsize == 0
    assert helpers._TOOLS_TOKEN_CACHE == {}


@pytest.mark.parametrize(
    "special_literal",
    ["<|endoftext|>", "<|endofprompt|>", "<|fim_prefix|>"],
)
def test_special_token_literals_encode_via_tiktoken_without_heuristic_inflation(
    special_literal: str,
) -> None:
    text = f"before {special_literal} " + ("abc " * 500)
    messages = [{"role": "user", "content": text}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "tool_with_special_doc",
                "description": f"doc with {special_literal}",
                "parameters": {"type": "object"},
            },
        }
    ]
    tokens, source = estimate_prompt_tokens_chain(_NoCounterProvider(), "gpt-4o", messages, tools)
    assert source == "tiktoken"
    assert tokens < len(text.encode("utf-8"))
    msg_tokens = estimate_message_tokens(messages[0])
    assert 0 < msg_tokens < len(text.encode("utf-8"))
    assert count_text_tokens(text) < len(text.encode("utf-8"))
