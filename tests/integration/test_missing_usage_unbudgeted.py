"""What the request held is not what an answer without usage is billed at."""

import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    CompletionUsage,
    Function,
)
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

import gateway.api.routes._pipeline as pipeline
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE

from .conftest import (
    FAKE_SEARCH,
    MODEL_NAME,
    build_test_client,
    declared_test_providers,
    price_fake_search,
    serve_search_tools,
)

USER_ID = "held-nothing-user"
# Long enough that the token estimate is a whole dollar, far from any rounding noise.
LONG_PROMPT = "x" * 40_000
# $1,000,000 per million input tokens: 10,000 estimated prompt tokens is $10,000 for the 40,000 characters.
TOKEN_RATE = 1_000_000.0
FLOOR = Decimal("10000")
# $0.01 per call, in the per-million-requests convention ``flat_request_cost`` uses.
SEARCH_RATE_PER_MILLION = 10_000.0
SEARCH_UNIT_COST = Decimal("0.01")
HIT_WITH_TEXT = {"url": "https://otari.example", "title": "Otari", "text": "Otari is a gateway."}


@pytest.fixture
def policy_client(postgres_url: str) -> Any:
    config = GatewayConfig(
        providers=declared_test_providers(),
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
    )
    yield from build_test_client(config)


def _price(client: TestClient, headers: dict[str, str]) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": MODEL_NAME,
            "input_price_per_million": TOKEN_RATE,
            "output_price_per_million": 0.0,
            "unit": "token",
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text


def _budget(client: TestClient, headers: dict[str, str]) -> str:
    created = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100_000.0}, headers=headers)
    assert created.status_code == 200, created.text
    budget_id: str = created.json()["budget_id"]
    return budget_id


def _key(client: TestClient, headers: dict[str, str], *, budget: str) -> dict[str, str]:
    """A key for ``USER_ID`` whose spend only a scoped ceiling caps when ``budget`` is ``scoped``."""
    user: dict[str, Any] = {"user_id": USER_ID}
    if budget == "user":
        user["budget_id"] = _budget(client, headers)
    created = client.post(f"{API_ROOT}/users", json=user, headers=headers)
    assert created.status_code == 200, created.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "held-nothing-key", "user_id": USER_ID}, headers=headers)
    assert key.status_code == 200, key.text
    if budget == "scoped":
        # The only ceiling the request holds against is the one on its own key.
        ceiling = client.post(
            f"{API_ROOT}/scoped-budgets",
            json={"scope_type": "api_token", "scope_id": key.json()["id"], "budget_id": _budget(client, headers)},
            headers=headers,
        )
        assert ceiling.status_code in (200, 201), ceiling.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _completion(usage: CompletionUsage | None) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-held-nothing",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=usage,
    )


def _chat(client: TestClient, headers: dict[str, str], *, stream: bool) -> Any:
    async def _acompletion(**_kwargs: Any) -> Any:
        if not stream:
            return _completion(None)

        async def _stream() -> Any:
            from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice

            yield ChatCompletionChunk(
                id="chunk-1",
                object="chat.completion.chunk",
                created=0,
                model=MODEL_NAME,
                choices=[ChunkChoice(index=0, delta=ChoiceDelta(role="assistant", content="hi"), finish_reason="stop")],
            )

        return _stream()

    with patch("gateway.api.routes.chat.acompletion", side_effect=_acompletion):
        return client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": MODEL_NAME, "messages": [{"role": "user", "content": LONG_PROMPT}], "stream": stream},
            headers=headers,
        )


def _row(make_session: Callable[[], Session], *, timeout: float = 3.0) -> UsageLog:
    """The request's usage row, polled because a background log writer commits it."""
    deadline = time.monotonic() + timeout
    while True:
        with make_session() as db:
            row = db.execute(select(UsageLog).where(UsageLog.user_id == USER_ID)).scalar_one_or_none()
            if row is not None:
                db.expunge(row)
                return row
        assert time.monotonic() < deadline, "the usage row was never written"
        time.sleep(0.1)


def _spend(db_session_factory: Callable[[], Session]) -> float:
    with db_session_factory() as db:
        user = db.query(User).filter(User.user_id == USER_ID).first()
        return float(user.spend) if user else 0.0


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("budget", ["none", "scoped"], ids=["no-budget", "scoped-only"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
def test_a_request_that_held_nothing_is_still_billed_its_estimate(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
    budget: str,
    policy: str,
) -> None:
    """A user with no budget holds zero for every request, so the hold cannot be what it is billed at."""
    _price(policy_client, master_key_header)
    headers = _key(policy_client, master_key_header, budget=budget)
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": policy}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text

    response = _chat(policy_client, headers, stream=stream)

    assert response.status_code == 200, response.text
    row = _row(db_session_factory)
    assert row.status == ("error" if policy == "fail" else "success")
    assert row.cost is not None and row.cost >= FLOOR
    assert _spend(db_session_factory) >= float(FLOOR)


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
def test_a_search_on_an_answer_without_usage_is_charged_once(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    policy: str,
) -> None:
    """The hold grew by the search and the row records it, so settling the row's total would bill the search twice."""
    _price(policy_client, master_key_header)
    price_fake_search(policy_client, master_key_header, per_million=SEARCH_RATE_PER_MILLION)
    config: GatewayConfig = policy_client.app.state.config  # type: ignore[attr-defined]
    serve_search_tools(monkeypatch, config, {FAKE_SEARCH: {"provider": "fake", "options": {"hits": [HIT_WITH_TEXT]}}})
    monkeypatch.setattr(config, "web_search_default_tool", FAKE_SEARCH)
    headers = _key(policy_client, master_key_header, budget="user")
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": policy}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text
    # One round asks the gateway for a search; the round after it answers with no usage at all.
    responses = [
        _completion(CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)).model_copy(
            update={
                "choices": [
                    Choice(
                        index=0,
                        message=ChatCompletionMessage(
                            role="assistant", content=None, tool_calls=cast(Any, _tool_call())
                        ),
                        finish_reason="tool_calls",
                    )
                ]
            }
        ),
        _completion(None),
    ]
    admitted: list[Decimal] = []
    reserve = pipeline.reserve_budget

    async def capture(*args: Any, **kwargs: Any) -> Any:
        admitted.append(Decimal(str(args[2])))
        return await reserve(*args, **kwargs)

    with (
        patch("gateway.services.mcp_loop.acompletion", new=AsyncMock(side_effect=responses)),
        patch.object(pipeline, "reserve_budget", capture),
    ):
        response = policy_client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": "what is otari"}],
                "tools": [{"type": "otari_web_search"}],
            },
            headers=headers,
        )

    assert response.status_code == 200, response.text
    row = _row(db_session_factory)
    assert row.tool_cost == SEARCH_UNIT_COST
    assert (row.billing_meters or {})[TOOL_METER_NAMESPACE]["web_search"]["billed"] == 1
    # The search is settled from the hold that grew for it, so the ledger carries the model's own estimate. Settling
    # the row's whole cost here would write the search's price into spend a second time.
    assert _spend(db_session_factory) == pytest.approx(float(admitted[0]), rel=1e-9)


def _tool_call() -> Any:
    return [
        ChatCompletionMessageFunctionToolCall(
            id="call_1",
            type="function",
            function=Function(name="web_search", arguments='{"query": "otari"}'),
        )
    ]
