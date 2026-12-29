"""Model calls of one role: structured calls, the retry ladder and attempts.

A :class:`ModelCaller` builds its chat model once and sends every request
through :func:`~autoexcerpter.common.structured.structured_call`. Each HTTP
attempt, retries included, runs inside :func:`autoexcerpter.ext.attempt`:
the attempt's identity supplies the key variable, ``commit`` records the
usage of a response, ``on_error`` records usage recovered from a failure,
on entry or of the request, and decides what the ladder of
:func:`~autoexcerpter.common.retry.call_with_retry` does next. Committed and
recovered usage is summed per role in :attr:`CallEnv.usage` and in every open
:func:`collect_usage` block; retry waits go to :meth:`RunEvents.waiting`.

With a recorder installed (:func:`~autoexcerpter.common.capture.use_recorder`),
each HTTP attempt runs in its own capture scope, and its
:class:`~autoexcerpter.common.capture.AttemptRecord` is stored before the call
returns, raises or retries. Verification has its own attempt role and charges
its usage to the summary model.
"""

from __future__ import annotations

import contextlib
import inspect
import itertools
import logging
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from autoexcerpter import ext
from autoexcerpter.common.capture import HttpAttempt
from autoexcerpter.common.rate_limit import RateLimiterRegistry
from autoexcerpter.common.retry import (
    Decision,
    RetryEvent,
    RetryHooks,
    StopSignal,
    call_with_retry,
    default_decision,
    heed_stop,
)
from autoexcerpter.common.structured import (
    PreparedRequest,
    StructuredRequest,
    StructuredResult,
    default_invoke,
    structured_call,
)
from autoexcerpter.common.usage import Usage, UsageTotals, usage_from_response
from autoexcerpter.events import NullEvents, RunEvents, Waiting
from autoexcerpter.llm.client import build_chat_model, resolve_provider
from autoexcerpter.llm.types import PhaseModel
from autoexcerpter.settings import Settings

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

__all__ = ["CallEnv", "HttpAttempt", "ModelCaller", "collect_usage"]

logger = logging.getLogger(__name__)

_CLIENT_ATTRIBUTES = (
    "root_async_client",
    "root_client",
    "async_client",
    "client",
    "_async_client",
    "_client",
)
"""Attributes under which LangChain chat models keep their SDK clients."""


async def _close_quietly(client: Any, method: str = "close") -> None:
    """Call ``client.<method>()``, awaiting an async closer; never raises."""
    close = getattr(client, method, None)
    if not callable(close):
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:  # noqa: BLE001 - closing is best effort
        logger.debug("Error closing client %r: %s", type(client).__name__, exc)


_SCOPE: ContextVar[tuple[UsageTotals, ...]] = ContextVar("usage_scope", default=())


@contextlib.contextmanager
def collect_usage() -> Iterator[UsageTotals]:
    """Collect, per role, the usage of the calls made inside the block.

    The block's task and the tasks it starts share the collector. An
    enclosing block also counts the calls of blocks nested in it, including
    those in child tasks; the run's totals in :attr:`CallEnv.usage` count the
    same calls as well.
    """
    totals = UsageTotals()
    token = _SCOPE.set(_SCOPE.get() + (totals,))
    try:
        yield totals
    finally:
        _SCOPE.reset(token)


@dataclass(frozen=True)
class CallEnv:
    """What the model calls of one run share.

    *limiters* holds one rate limiter per provider, *usage* the token totals
    per role, and *events* receives the retry waits. *prepared* holds the
    caller of each role, which the items share with its connections; *callers*
    every caller built, which :meth:`aclose` closes at the end of the run.
    *stop* is the run's stop signal: once a call stops the run, no call of
    any caller sends another request.
    """

    settings: Settings = field(default_factory=Settings)
    limiters: RateLimiterRegistry = field(default_factory=RateLimiterRegistry)
    usage: UsageTotals = field(default_factory=UsageTotals)
    events: RunEvents = field(default_factory=NullEvents)
    prepared: dict[str, ModelCaller] = field(default_factory=dict)
    callers: list[ModelCaller] = field(default_factory=list)
    stop: StopSignal = field(default_factory=StopSignal)

    @classmethod
    def create(
        cls, settings: Settings | None = None, events: RunEvents | None = None
    ) -> CallEnv:
        """Return a fresh environment with the rate limits of *settings*."""
        settings = settings or Settings()
        return cls(
            settings=settings,
            limiters=RateLimiterRegistry(settings.rate_limits),
            usage=UsageTotals(),
            events=events or NullEvents(),
        )

    def prepare(self, role: str, phase: PhaseModel) -> None:
        """Build the caller of *role* now, ahead of the items.

        Raises what :class:`ModelCaller` raises, for example ``OSError`` when
        the key variable is unset.
        """
        self.prepared[role] = self._build(role, phase)

    def caller(self, role: str, phase: PhaseModel) -> ModelCaller:
        """Return the caller of *role*, built anew only for another *phase*."""
        prepared = self.prepared.get(role)
        if prepared is None or prepared.phase != phase:
            self.prepare(role, phase)
        return self.prepared[role]

    def _build(self, role: str, phase: PhaseModel) -> ModelCaller:
        caller = ModelCaller(role, phase, self)
        self.callers.append(caller)
        return caller

    async def aclose(self) -> None:
        """Close the HTTP clients of every caller built; never raises."""
        callers = list(self.callers)
        self.callers.clear()
        self.prepared.clear()
        for caller in callers:
            await caller.aclose()


class ModelCaller:
    """Send the requests of one role of a run.

    The chat model is built once, here, through an attempt that is not
    entered; an attempt whose identity names another key variable gets a
    client of its own.
    """

    def __init__(self, role: str, phase: PhaseModel, env: CallEnv) -> None:
        self.role = role
        self.phase = phase
        self.env = env
        self.provider: str = resolve_provider(phase)
        self._policy = env.settings.retry.policy()
        self._clients: dict[str, BaseChatModel] = {}
        self.model: BaseChatModel = self._attempt().build()

    def _attempt(self) -> ext.Attempt[BaseChatModel]:
        return ext.attempt(
            self.role,
            self.provider,
            None,
            settings=self.env.settings,
            build_client=self.client_for,
            endpoint=self.phase.endpoint,
            model=self.phase.name,
        )

    def client_for(self, identity: ext.Identity) -> BaseChatModel:
        """Return the client for an attempt identity, building it if new."""
        client = self._clients.get(identity.api_key_env)
        if client is None:
            client = build_chat_model(
                self.phase,
                self.env.settings.timeouts,
                api_key_env=identity.api_key_env,
            )
            self._clients[identity.api_key_env] = client
        return client

    async def call(
        self,
        messages: Sequence[Any],
        request: StructuredRequest,
        *,
        label: str,
        record_role: str | None = None,
    ) -> StructuredResult:
        """Request one answer in ``request.response_format``.

        *record_role* overrides the role on stored attempts only. Transient
        errors are retried by the ladder and the last one propagates.

        Raises:
            RunStopped: A failed attempt stopped the run, or the run had
                stopped before this call; the second sends no request.
        """
        numbers = itertools.count(1)

        async def invoke(prepared: PreparedRequest, sent: Sequence[Any]) -> Any:
            return await self._with_retries(prepared, sent, label, numbers, record_role)

        return await structured_call(self.model, messages, request, invoke=invoke)

    def _record(self, usage: Usage) -> None:
        if usage.is_empty:
            return
        self.env.usage.add(self.role, usage)
        for scope in _SCOPE.get():
            scope.add(self.role, usage)

    async def _with_retries(
        self,
        prepared: PreparedRequest,
        messages: Sequence[Any],
        label: str,
        numbers: Iterator[int] | None = None,
        record_role: str | None = None,
    ) -> Any:
        decisions: list[Decision] = []
        counter = numbers if numbers is not None else itertools.count(1)

        def failed(attempt: ext.Attempt[BaseChatModel], exc: Exception) -> None:
            decision = attempt.on_error(exc)
            # Before the attempt is recorded, so no other call starts meanwhile.
            heed_stop(self.env.stop, decision, exc)
            decisions.append(decision)

        async def one_attempt() -> Any:
            attempt = self._attempt()
            async with contextlib.AsyncExitStack() as stack:
                try:
                    call = await stack.enter_async_context(attempt)
                except Exception as exc:
                    failed(attempt, exc)
                    self._record(attempt.usage)
                    raise
                http = HttpAttempt(
                    provider=self.provider,
                    model=self.phase.name,
                    role=record_role or self.role,
                    attempt=next(counter),
                    label=label,
                )
                try:
                    with http.capturing():
                        response = await default_invoke(
                            prepared.for_model(call.client), messages
                        )
                except Exception as exc:
                    failed(call, exc)
                    self._record(call.usage)
                    await http.store(usage=call.usage, error=exc)
                    raise
                usage = usage_from_response(response)
                call.commit(usage)
                self._record(call.usage)
                await http.store(response=response, usage=usage)
                return response

        def decide(exc: BaseException) -> Decision:
            return decisions.pop() if decisions else default_decision(exc)

        hooks = RetryHooks(
            on_error=decide,
            on_retry=self._report_retry,
            gate=self.env.limiters.get(self.provider),
            stop=self.env.stop,
        )
        return await call_with_retry(
            one_attempt, policy=self._policy, hooks=hooks, label=label
        )

    async def aclose(self) -> None:
        """Close the SDK clients of every chat model built; never raise.

        Closing them closes the hooked httpx2 clients too.
        """
        models, self._clients = list(self._clients.values()), {}
        for model in models:
            for attr in _CLIENT_ATTRIBUTES:
                await _close_quietly(getattr(model, attr, None))
            # A google-genai client closes its async httpx2 client apart.
            aio = getattr(getattr(model, "client", None), "aio", None)
            await _close_quietly(aio, "aclose")

    def _report_retry(self, event: RetryEvent) -> None:
        self.env.events.waiting(
            Waiting(
                reason=(
                    f"{event.label or self.role}: {event.kind.value} on attempt "
                    f"{event.attempt}, {event.decision.value}"
                ),
                seconds=event.delay,
            )
        )
