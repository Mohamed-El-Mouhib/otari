"""The pass-through tail settles or refunds a reservation on every exit.

A client that hangs up cancels the request task, so the provider call and the
settlement after it can each be interrupted. The reservation is placed before
dispatch, so leaving it alone holds the estimate against the user until the TTL
sweep reclaims it, and refunding it after the provider answered gives back a hold
the provider's bill kept. Every request here was served, so every one of them
settles, whether the interruption lands mid-settle, mid-charge or mid-refund.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from any_llm.constants import LLMProvider
from fastapi import Response
from starlette.applications import Starlette
from starlette.requests import Request

from gateway.api.routes import _passthrough as _passthrough_module
from gateway.api.routes._passthrough import run_passthrough
from gateway.core.config import GatewayConfig
from gateway.services.budgets import ReservationHandle
from gateway.services.inference import PassthroughBilling, ReportedUsage
from gateway.services.provider_kwargs import ResolvedProvider

_HELD = Decimal("1.25")
_SETTLED = Decimal("0.40")

_SCAFFOLD = "gateway.api.routes._passthrough"


def _request() -> Request:
    app = Starlette()
    app.state.unavailable_model_reporter = SimpleNamespace(report=lambda *_args, **_kwargs: None)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/embeddings",
            "raw_path": b"/v1/embeddings",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
            "app": app,
        },
        receive,
    )


class _StubDb:
    """The request session, which these requests only roll back to recover from a failure."""

    def __init__(self) -> None:
        self.rollbacks = 0

    def begin_nested(self) -> Any:
        return _Savepoint()

    async def rollback(self) -> None:
        self.rollbacks += 1


class _Savepoint:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


async def _nothing(*_args: object, **_kwargs: object) -> None:
    return None


async def _lookup(*_args: object, **_kwargs: object) -> object:
    return None


class _Ledger:
    """What the budget service would have written, as the scaffold asks it to.

    ``settle`` stands in for :func:`reconcile_reservation` and ``refund`` for
    :func:`refund_reservation`, which one request reaches at most once between
    them: the one it becomes terminal with is the one recorded.
    """

    def __init__(self) -> None:
        self.settled: list[Decimal] = []
        self.refunded: list[Decimal] = []

    async def settle(self, _db: object, handle: ReservationHandle, cost: object, **_kwargs: object) -> None:
        self.settled = [Decimal(str(cost))]

    async def refund(self, _db: object, handle: ReservationHandle) -> None:
        self.refunded.append(handle.estimate)


class _Charge:
    """A deployment charge that records what it settled at, and waits for the test before it settles."""

    def __init__(self) -> None:
        self.starting = asyncio.Event()
        self.release = asyncio.Event()
        self.settled: list[Decimal | None] = []

    async def settle(
        self,
        cost: Decimal | None,
        *,
        savepoint: Callable[[], Any],
        **_kwargs: object,
    ) -> None:
        # The charge is in flight from here, so a cancellation now lands inside it.
        self.starting.set()
        await self.release.wait()
        async with savepoint():
            self.settled.append(cost)


def _patch_ledger(monkeypatch: pytest.MonkeyPatch, ledger: _Ledger) -> None:
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", ledger.settle)


def _patch_scaffold(monkeypatch: pytest.MonkeyPatch, refund: Callable[..., Awaitable[None]]) -> None:
    """Stand in for every call the scaffold makes around the provider call, ``refund`` included."""

    async def reserve(*_args: object, **_kwargs: object) -> ReservationHandle:
        return ReservationHandle(
            user_id="user-1", estimate=_HELD, reserved=True, strategy="for_update", scope_ceilings=()
        )

    async def workspace(*_args: object, **_kwargs: object) -> uuid.UUID:
        return uuid.uuid4()

    async def organization(*_args: object, **_kwargs: object) -> uuid.UUID:
        return uuid.uuid4()

    patches: dict[str, Any] = {
        "refund_reservation": refund,
        "reserve_budget": reserve,
        "resolve_workspace_id": workspace,
        "organization_for_workspace_id": organization,
        "check_rate_limit": _nothing,
        "country_gate_for": _nothing,
        "resolve_request_allowlist": _nothing,
        "organization_key_refusal": lambda *_a, **_k: None,
        "ensure_provider_country": lambda *_a, **_k: None,
        "model_provider_port_on": lambda *_a, **_k: object(),
        "serve_on_hosted_provider": _nothing,
        "release_session": _nothing,
        "track_request": lambda *_a, **_k: None,
        "record_attempt": lambda *_a, **_k: None,
        "resolve_model_pricing": _lookup,
        "resolve_provider_selector": lambda *_a, **_k: ResolvedProvider(
            instance="openai",
            provider=LLMProvider.OPENAI,
            model="text-embedding-3-small",
            kwargs={"api_key": "sk-test"},
        ),
    }
    for name, replacement in patches.items():
        monkeypatch.setattr(f"{_SCAFFOLD}.{name}", replacement)


def _request_args(
    call_provider: Callable[[ResolvedProvider], Awaitable[object]],
    log_writer: Any = None,
    db: Any = None,
) -> dict[str, Any]:
    api_key = SimpleNamespace(
        id="key-1",
        user_id="user-1",
        exclude_from_budget=False,
        reject_user_mismatch=None,
        is_service_key=False,
    )
    return {
        "endpoint": "/v1/embeddings",
        "raw_request": _request(),
        "response": Response(),
        "auth_result": (api_key, False),
        "db": _StubDb() if db is None else db,
        "config": GatewayConfig(),
        "log_writer": SimpleNamespace(put=_nothing) if log_writer is None else log_writer,
        "model": "openai/text-embedding-3-small",
        "user": None,
        "budgets": SimpleNamespace(),
        "lookup_pricing": False,
        "billing": PassthroughBilling(
            report=lambda _result: ReportedUsage(input_tokens=10), meter=None, reports_tokens=True
        ),
        "estimate": lambda _pricing: _HELD,
        "call_provider": call_provider,
    }


def _priced(monkeypatch: pytest.MonkeyPatch) -> None:
    charged = SimpleNamespace(cost=_SETTLED, meters={}, lines=[])
    monkeypatch.setattr(_passthrough_module, "price_usage", lambda *_args, **_kwargs: charged)


async def _answer(_resolved: ResolvedProvider) -> object:
    return object()


async def _echo_provider(resolved: ResolvedProvider) -> object:
    """A result the scaffold can relabel, for a request whose alias rewrites its model."""
    return resolved


def _held(call: Callable[[], Coroutine[Any, Any, Any]]) -> tuple[asyncio.Task[Any], asyncio.Event, asyncio.Event]:
    """Run ``call`` as the request task, plus the two events a step it reaches holds on.

    The two are for the test to hand to the step it wants to catch mid-way: one
    it sets when the step has started, and one it sets to let the step finish.
    """
    return asyncio.ensure_future(call()), asyncio.Event(), asyncio.Event()


@pytest.mark.asyncio
async def test_a_disconnect_during_the_provider_call_releases_the_budget_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _Ledger()
    _patch_ledger(monkeypatch, ledger)
    calling, called, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def call_provider(_resolved: ResolvedProvider) -> object:
        called.set()
        await calling.wait()
        await release.wait()
        return object()

    request, _, _ = _held(lambda: run_passthrough(**_request_args(call_provider)))
    await called.wait()
    request.cancel()
    await asyncio.sleep(0)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == [_HELD]
    assert ledger.settled == []


@pytest.mark.asyncio
async def test_a_disconnect_during_the_usage_write_settles_the_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _Ledger()
    _patch_ledger(monkeypatch, ledger)
    _priced(monkeypatch)
    writing, written, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def put(_row: object) -> None:
        writing.set()
        await written.wait()
        await release.wait()
        raise RuntimeError("the log pool is exhausted")

    request, _, _ = _held(lambda: run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put))))
    await writing.wait()
    request.cancel()
    written.set()
    await asyncio.sleep(0)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


def _slow_settle(ledger: _Ledger, settling: asyncio.Event, release: asyncio.Event) -> Callable[..., Awaitable[None]]:
    """A settle that reports it started and waits for the test to let it finish."""

    async def settle(db: object, handle: ReservationHandle, cost: object, **kwargs: object) -> None:
        settling.set()
        await release.wait()
        await _Ledger.settle(ledger, db, handle, cost, **kwargs)

    return settle


@pytest.mark.asyncio
async def test_a_disconnect_while_the_reservation_settles_finishes_the_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _Ledger()
    settling, release = asyncio.Event(), asyncio.Event()
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", _slow_settle(ledger, settling, release))
    _priced(monkeypatch)

    request, _, _ = _held(lambda: run_passthrough(**_request_args(_answer)))
    await settling.wait()
    request.cancel()
    await asyncio.sleep(0)
    # The disconnect waits for the charge instead of cutting the settle short.
    assert not request.done()
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_disconnect_by_canceling_the_scope_settles_the_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that hangs up cancels the request's scope, which is not the same as ``task.cancel()``."""
    ledger = _Ledger()
    settling, release = asyncio.Event(), asyncio.Event()
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", _slow_settle(ledger, settling, release))
    _priced(monkeypatch)
    scopes: list[anyio.CancelScope] = []

    async def request() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await run_passthrough(**_request_args(_answer))

    asking = asyncio.ensure_future(request())
    await settling.wait()
    scopes[0].cancel()
    release.set()
    await asking

    assert scopes[0].cancelled_caught is True
    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_second_disconnect_while_the_reservation_settles_still_lets_it_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _Ledger()
    settling, release = asyncio.Event(), asyncio.Event()
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", _slow_settle(ledger, settling, release))
    _priced(monkeypatch)

    request, _, _ = _held(lambda: run_passthrough(**_request_args(_answer)))
    await settling.wait()
    request.cancel()
    await asyncio.sleep(0)
    request.cancel()
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_disconnect_while_the_deployment_charge_settles_still_charges_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The charge runs inside the shielded settlement, so a cancellation there finishes it."""
    ledger = _Ledger()
    _patch_ledger(monkeypatch, ledger)
    _priced(monkeypatch)
    charge = _Charge()

    async def admit(*_args: object, **_kwargs: object) -> _Charge:
        return charge

    async def hosted(_config: object, _port: object, resolved: ResolvedProvider, **_kwargs: object) -> ResolvedProvider:
        return resolved

    monkeypatch.setattr(_passthrough_module, "admit_deployment_paid", admit)
    monkeypatch.setattr(_SCAFFOLD + ".billing_port_on", lambda *_a, **_k: None)
    monkeypatch.setattr(_SCAFFOLD + ".log_gateway_rejection", _nothing)
    monkeypatch.setattr(_SCAFFOLD + ".serve_on_hosted_provider", hosted)
    request, _, _ = _held(lambda: run_passthrough(**_request_args(_echo_provider)))
    await charge.starting.wait()
    request.cancel()
    await asyncio.sleep(0)
    # The disconnect waits for the charge instead of dropping it with the session.
    assert not request.done()
    charge.release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert charge.settled == [_SETTLED]
    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_failed_reservation_settle_rolls_back_and_records_the_held_estimate(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ledger = _Ledger()
    attempts: list[Decimal] = []

    async def settle(db: object, handle: ReservationHandle, cost: object, **kwargs: object) -> None:
        attempts.append(Decimal(str(cost)))
        if len(attempts) == 1:
            raise RuntimeError("settlement row is gone")
        await _Ledger.settle(ledger, db, handle, cost, **kwargs)

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    _priced(monkeypatch)
    db = _StubDb()

    with caplog.at_level("ERROR"):
        await run_passthrough(**_request_args(_answer, db=db))

    # The request was served, so a settle that failed gives its hold back to nobody and
    # records the estimate it held rather than leaving the spend out of the budget. The
    # session is rolled back first, or the second write could not run at all.
    assert db.rollbacks == 1
    assert ledger.refunded == []
    assert attempts == [_SETTLED, _HELD]
    assert ledger.settled == [_HELD]
    assert "recording the held estimate" in caplog.text


@pytest.mark.asyncio
async def test_a_pricing_error_on_a_served_request_records_the_held_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _Ledger()

    def price(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("the rate's rules do not fit these facts")

    _patch_ledger(monkeypatch, ledger)
    monkeypatch.setattr(f"{_SCAFFOLD}.price_usage", price)
    db = _StubDb()

    with pytest.raises(RuntimeError):
        await run_passthrough(**_request_args(_answer, db=db))

    assert db.rollbacks == 1
    assert ledger.refunded == []
    assert ledger.settled == [_HELD]


@pytest.mark.asyncio
async def test_a_failed_usage_write_still_settles_the_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _Ledger()
    _patch_ledger(monkeypatch, ledger)
    _priced(monkeypatch)

    async def put(_row: object) -> None:
        raise RuntimeError("the log pool is exhausted")

    await run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put)))

    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_failed_refund_late_in_the_provider_call_records_the_held_estimate(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The refund now runs outside any handler, so an error in it is the one a held estimate still covers."""
    ledger = _Ledger()
    refunding, failed, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def refund(_db: object, handle: ReservationHandle) -> None:
        refunding.set()
        await failed.wait()
        await release.wait()
        raise RuntimeError("the reservation row is gone")

    _patch_scaffold(monkeypatch, refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", ledger.settle)
    calling, release_call = asyncio.Event(), asyncio.Event()

    async def call_provider(_resolved: ResolvedProvider) -> object:
        calling.set()
        await release_call.wait()
        return object()

    request, _, _ = _held(lambda: run_passthrough(**_request_args(call_provider)))
    await calling.wait()
    request.cancel()
    release_call.set()
    await refunding.wait()
    failed.set()
    await asyncio.sleep(0)
    release.set()

    with caplog.at_level("ERROR"):
        with pytest.raises(asyncio.CancelledError):
            await request

    assert ledger.settled == [_HELD]
    assert "recording the held estimate" in caplog.text
