"""Request-budget accounting for replayed Responses reasoning (package A1).

An encrypted reasoning blob is opaque base64. Its model cost follows its decoded
size (the estimator the message accounting uses), not its text tokenization, so
pre-flight admission must agree with compaction.
"""

from __future__ import annotations

import base64
import random
from typing import Any

import pytest

from kohaku.providers.openai_responses.reasoning_replay import (
    estimate_reasoning_replay_tokens,
)
from kohaku.providers.request_budget import (
    FinalizedRequestBudgetExceeded,
    ProviderRequestLimits,
    TransportIdentity,
    measure_finalized_request,
    validate_finalized_request,
)

WINDOW = 200_000
IDENTITY = TransportIdentity("openai", "openai_responses", "gpt-6.2-sol")


def _blob(decoded_bytes: int) -> str:
    raw = random.Random(7).randbytes(decoded_bytes)
    return base64.b64encode(raw).decode("ascii")


def _body(blob: str, *, item_type: str = "reasoning") -> dict[str, Any]:
    return {
        "model": "gpt-6.2-sol",
        "store": False,
        "instructions": "be brief",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": item_type, "summary": [], "encrypted_content": blob},
            {"role": "user", "content": [{"type": "input_text", "text": "go on"}]},
        ],
    }


def _limits() -> ProviderRequestLimits:
    return ProviderRequestLimits(total_tokens=WINDOW, completion_reserve_tokens=8_000)


def _measure(body: dict[str, Any]) -> Any:
    return measure_finalized_request(IDENTITY, body, _limits())


def test_large_blob_is_counted_by_decoded_size_and_admitted() -> None:
    blob = _blob(300_000)  # 400k base64 characters
    estimate = estimate_reasoning_replay_tokens({"items": [{"encrypted_content": blob}]})
    assert estimate == 75_000

    measurement = _measure(_body(blob))
    assert measurement.fits
    assert estimate <= measurement.input_tokens < estimate + 200
    assert "responses_encrypted_reasoning" in measurement.source
    validate_finalized_request(IDENTITY, _body(blob), _limits())


def test_blob_is_never_counted_as_zero() -> None:
    blob = _blob(120_000)
    estimate = estimate_reasoning_replay_tokens({"items": [{"encrypted_content": blob}]})
    with_blob = _measure(_body(blob)).input_tokens
    without = _measure(_body("")).input_tokens
    assert with_blob - without >= estimate
    assert with_blob - without <= estimate + 50


def test_counted_blob_still_rejects_when_it_truly_exceeds_the_window() -> None:
    blob = _blob(1_000_000)  # 250k estimated tokens > 200k window
    with pytest.raises(FinalizedRequestBudgetExceeded):
        validate_finalized_request(IDENTITY, _body(blob), _limits())


def test_estimate_grows_with_blob_size() -> None:
    small = _measure(_body(_blob(40_000))).input_tokens
    large = _measure(_body(_blob(80_000))).input_tokens
    assert large - small >= 9_000


def test_only_reasoning_items_get_decoded_size_accounting() -> None:
    blob = _blob(60_000)
    reasoning = _measure(_body(blob)).input_tokens
    other = _measure(_body(blob, item_type="compaction")).input_tokens
    assert other > reasoning * 2


def test_blob_outside_responses_input_is_tokenized_as_text() -> None:
    blob = _blob(60_000)
    body = _body("")
    body["metadata"] = {"type": "reasoning", "encrypted_content": blob}
    discounted = _measure(_body(blob)).input_tokens
    assert _measure(body).input_tokens > discounted * 2


@pytest.mark.parametrize(
    "transport",
    ["azure_openai_responses", "openai_codex_responses"],
)
def test_other_responses_transports_share_the_accounting(transport: str) -> None:
    blob = _blob(300_000)
    identity = TransportIdentity("openai", transport, "gpt-6.2-sol")
    measurement = measure_finalized_request(identity, _body(blob), _limits())
    assert measurement.fits
    assert measurement.input_tokens < 76_000
