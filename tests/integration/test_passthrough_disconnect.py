"""A pass-through request a client dropped after the provider answered still settles on PostgreSQL.

The settle claims the reservation's ledger row and commits the spend with that claim,
so an interrupted or failed settlement is not a smaller charge: it is a reservation
left active, which the TTL sweep later reclaims while the spend is never recorded, or
a session left needing a rollback, which makes the fallback's own write raise
``PendingRollbackError`` instead. Each case hooks the settle where it has already
written, and reads back what the user's budget and the ledger actually hold.

The probe overlay stands in for the provider fleet and the billing ledger, as the
deployment-paid suite's does, so these requests are deployment-paid and carry a
wallet charge that has to land with the settlement.
"""

import asyncio
import concurrent.futures
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.api.routes import _passthrough as _passthrough
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.budgets import BudgetReservation
from gateway.models.usage import UsageLog

from .conftest import ALL_KEY_SCOPES, build_test_client

MODULE = "probe_passthrough_disconnect"
PROBE_BOOTSTRAP = """
from gateway.container import Container
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import HostedCredential, ModelProviderPort

LEDGER = []


class Fleet:
    def __init__(self, session):
        del session

    async def resolve_hosted_credential(self, *, organization_id, workspace_id, provider, model):
        if provider != "openai":
            return None
        return HostedCredential(api_key="fleet-key", api_base=None, response_provider="openai")

    async def get_hosted_models(self, *, organization_id):
        return {"openai": None}


class ProbeBilling:
    def __init__(self, session):
        self.session = session

    async def apply_due_credit(self, *, organization_id):
        return None

    async def require_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id, api_key_id=None):
        return None

    async def has_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id):
        return True

    async def concurrency_limit(self, *, organization_id, billed, actor_user_id):
        return None

    async def hold(self, *, organization_id, amount):
        raise AssertionError("no holds on the pass-through path")

    async def release_hold(self, *, organization_id, amount):
        raise AssertionError("no holds on the pass-through path")

    async def charge(
        self, *, organization_id, amount, billed, tools, description=None, actor_user_id=None, api_key_id=None
    ):
        LEDGER.append(("charge", str(organization_id), amount, description, api_key_id))


def register(container: Container) -> None:
    container.bind(ModelProviderPort, Fleet)
    container.bind(BillingPort, ProbeBilling)
"""

MASTER = {API_KEY_HEADER: "Bearer test-master-key"}
USAGE = Usage(prompt_tokens=15, total_tokens=15)
# $1,000 per million tokens, so what this request reports costs $0.015. It is reserved at
# the same rate from the prompt's length (about two tokens of "hi"), which is $0.001, and
# that estimate is what a settle that never wrote falls back to.
COST = Decimal("0.015")
HELD = Decimal("0.001")
USER_ID = "dropped"


@pytest.fixture(autouse=True)
def _no_ambient_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's own shell key would credential the ladder and skip the fleet."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fleet(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    (tmp_path / f"{MODULE}.py").write_text(PROBE_BOOTSTRAP)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(MODULE, None)
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={"anthropic": {"api_key": "sk-ant"}},
        bootstrap=f"{MODULE}:register",
    )
    try:
        for client in build_test_client(config):
            yield client, sys.modules[MODULE]
    finally:
        sys.modules.pop(MODULE, None)


def _price(client: TestClient) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:text-embedding-3-small",
            "input_price_per_million": 1000.0,
            "output_price_per_million": 0.0,
        },
        headers=MASTER,
    )
    assert response.status_code == 200, response.text


def _key(client: TestClient) -> dict[str, Any]:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=MASTER)
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": USER_ID, "budget_id": budget.json()["budget_id"]}, headers=MASTER
    )
    assert user.status_code == 200, user.text
    created = client.post(
        f"{API_ROOT}/keys", json={"scopes": ALL_KEY_SCOPES, "key_name": USER_ID, "user_id": USER_ID}, headers=MASTER
    )
    assert created.status_code == 200, created.text
    key: dict[str, Any] = created.json()
    return key


def _embed(client: TestClient, key: dict[str, Any], *, request: "_Request | None" = None) -> Any:
    """Post one embeddings request on the fleet's credential."""
    embedded = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1], index=0, object="embedding")],
        model="text-embedding-3-small",
        object="list",
        usage=USAGE,
    )

    async def answering(**_kwargs: Any) -> CreateEmbeddingResponse:
        if request is not None:
            request.remember()
        return embedded

    calling = AsyncMock(side_effect=answering)
    with patch("gateway.api.routes.embeddings.aembedding", new=calling):
        return client.post(
            f"{API_ROOT}/embeddings",
            json={"model": "openai:text-embedding-3-small", "input": "hi"},
            headers={API_KEY_HEADER: f"Bearer {key['key']}"},
        )


def _budget(client: TestClient) -> tuple[float, float]:
    """The user's spend and what it still holds, as its budget row records them."""
    user = client.get(f"{API_ROOT}/users/{USER_ID}", headers=MASTER).json()
    return user["spend"], user["reserved"]


async def _probe() -> None:
    return None


def _reservation_status(make_session: Callable[[], Session]) -> str:
    with make_session() as db:
        (status,) = db.scalars(select(BudgetReservation.status).where(BudgetReservation.user_id == USER_ID))
        return str(status)


def _usage_statuses(make_session: Callable[[], Session]) -> list[str]:
    with make_session() as db:
        return list(db.scalars(select(UsageLog.status).where(UsageLog.user_id == USER_ID)))


class _Request:
    """Tracks the task that runs the request, so a drop cancels it the way a hung-up client does.

    The settle runs as a task of its own, so the test cannot take its task off a
    frame while inside it. The request's own task is saved by the ``aembedding``
    call the scaffold makes first, which is not the settle's.
    """

    def __init__(self) -> None:
        self.task: asyncio.Task[Any] | None = None

    def remember(self) -> None:
        self.task = asyncio.current_task()

    def cancel(self) -> None:
        assert self.task is not None
        self.task.cancel()


class _Drop:
    """What the request's first settle does once it has begun: it is cancelled, or it fails.

    The settle is cancelled only after it has yielded once, so the hook runs on
    the settle's own task rather than on the caller's.
    """

    def __init__(self, request: _Request, becomes: Exception | None) -> None:
        self._request = request
        self._becomes = becomes
        self.reached = asyncio.Event()
        self.calls = 0

    async def __call__(self, settle: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        self.calls += 1
        if self.calls == 1:
            self.reached.set()
            await asyncio.sleep(0)
            if self._becomes is None:
                # The claim is written and uncommitted, which is all a dropped client leaves behind.
                self._request.cancel()
            else:
                raise self._becomes
            await asyncio.sleep(0)
        await settle(*args, **kwargs)


@contextmanager
def _drops(request: _Request, becomes: Exception | None) -> Iterator[_Drop]:
    """Make the request's first settle drop after it starts, then settle normally."""
    from gateway.services import budgets

    drop = _Drop(request, becomes)

    async def reconciling(*args: Any, **kwargs: Any) -> None:
        await drop(budgets.reconcile_reservation, *args, **kwargs)

    with patch.object(_passthrough, "reconcile_reservation", reconciling):
        yield drop


def test_a_drop_during_the_settle_still_records_the_spend(
    fleet: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """A hang-up at the claim settles the reservation instead of leaving it for the sweep."""
    client, probe = fleet
    _price(client)
    key = _key(client)
    request = _Request()

    with _drops(request, None) as drop, pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)):
        _embed(client, key, request=request)

    assert drop.reached.is_set()
    spend, reserved = _budget(client)
    # The interruption is no smaller a charge: the settle finished and committed what it priced.
    assert reserved == pytest.approx(0.0)
    assert spend == pytest.approx(float(COST))
    assert _reservation_status(db_session_factory) == "settled"
    # The wallet charge lands with the settlement that commits it, so a dropped request is not free.
    assert [entry[:3] for entry in probe.LEDGER] == [("charge", probe.LEDGER[0][1], COST)]


def test_a_failed_settle_rolls_back_and_records_the_held_estimate(
    fleet: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """A settle a database error interrupts leaves the session unusable; the fallback rolls it back first."""
    client, probe = fleet
    _price(client)
    key = _key(client)

    request = _Request()
    with _drops(request, RuntimeError("the settlement row is gone")) as drop:
        response = _embed(client, key, request=request)

    assert drop.reached.is_set()
    assert response.status_code == 200, response.text
    spend, reserved = _budget(client)
    # Neither the reservation nor the spend is what the settle would have written: the hold is back
    # and the estimate it held is what was recorded, which is all a settle that never got to write can owe.
    assert reserved == pytest.approx(0.0)
    assert spend == pytest.approx(float(HELD))
    assert _reservation_status(db_session_factory) == "settled"
    assert _usage_statuses(db_session_factory) == ["success"]
    assert [entry[:3] for entry in probe.LEDGER] == [("charge", probe.LEDGER[0][1], COST)]
