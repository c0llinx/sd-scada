# Copyright 2024 SD-SCADA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Async publish/subscribe event backbone for the SD-SCADA simulator."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Set


@dataclass(frozen=True)
class Event:
    """Immutable event that flows through the :class:`EventBus`.

    Attributes
    ----------
    event_type:
        Dot-separated event type string, e.g. ``"task.arrived"`` or
        ``"node.crashed"``.
    timestamp:
        Unix timestamp (seconds, float) at which the event was created.
    source:
        Identifier of the component that published the event.
    data:
        Arbitrary payload associated with the event.
    """

    event_type: str
    timestamp: float
    source: str
    data: Any = field(default=None)


class EventBus:
    """Asynchronous publish/subscribe event bus with wildcard and replay support.

    Features
    --------
    * **Typed subscriptions** -- subscribe to a specific ``event_type`` string.
    * **Wildcard subscriptions** -- subscribe to ``"*"`` to receive *every*
      published event.
    * **Event history** -- a bounded FIFO buffer keeps the most recent events
      for later replay / inspection.
    * **Async callbacks** -- both regular (sync) and ``async`` callbacks are
      supported.  Sync callbacks are executed directly; async callbacks are
      scheduled on the running event loop.

    Parameters
    ----------
    history_size:
        Maximum number of events to keep in the replay buffer.  Set to ``0``
        to disable history entirely.
    """

    WILDCARD: str = "*"

    def __init__(self, history_size: int = 10_000) -> None:
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self._history_size: int = max(history_size, 0)
        self._history: Deque[Event] = deque(maxlen=self._history_size if self._history_size > 0 else None)
        # When history is disabled we still keep the deque but never append.

    # ------------------------------------------------------------------
    # Subscription management
    # ------------------------------------------------------------------

    def subscribe(self, event_type: str, callback: Callable) -> None:
        """Register *callback* for events of the given *event_type*.

        Use ``event_type="*"`` to subscribe to **all** events (wildcard).

        Parameters
        ----------
        event_type:
            The event type string to listen for, or ``"*"`` for wildcard.
        callback:
            A callable (sync or async) that accepts a single :class:`Event`
            argument.
        """
        if callback not in self._subscribers[event_type]:
            self._subscribers[event_type].append(callback)

    def unsubscribe(self, event_type: str, callback: Callable) -> None:
        """Remove a previously registered *callback* for *event_type*.

        Silently does nothing if the callback was not subscribed.

        Parameters
        ----------
        event_type:
            The event type the callback was registered for.
        callback:
            The callback to remove.
        """
        try:
            self._subscribers[event_type].remove(callback)
        except ValueError:
            pass
        # Clean up empty lists to avoid unbounded key growth.
        if not self._subscribers[event_type]:
            del self._subscribers[event_type]

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def publish(self, event_type: str, data: Any = None, source: str = "") -> Event:
        """Create and dispatch an :class:`Event` to all matching subscribers.

        The event is delivered to:

        1. All callbacks subscribed to the exact *event_type*.
        2. All callbacks subscribed to the wildcard (``"*"``).

        Parameters
        ----------
        event_type:
            The event type string (e.g. ``"task.completed"``).
        data:
            Arbitrary payload to attach to the event.
        source:
            Identifier of the publishing component.

        Returns
        -------
        Event:
            The event object that was dispatched.
        """
        event = Event(
            event_type=event_type,
            timestamp=time.time(),
            source=source,
            data=data,
        )

        # Store in history (if enabled)
        if self._history_size > 0:
            self._history.append(event)

        # Dispatch to exact-match subscribers
        self._dispatch(event, self._subscribers.get(event_type, []))

        # Dispatch to wildcard subscribers (skip if the event_type *is* the
        # wildcard itself to avoid double-delivery).
        if event_type != self.WILDCARD:
            self._dispatch(event, self._subscribers.get(self.WILDCARD, []))

        return event

    # ------------------------------------------------------------------
    # History / replay
    # ------------------------------------------------------------------

    def get_history(
        self,
        event_type: Optional[str] = None,
        last_n: Optional[int] = None,
    ) -> List[Event]:
        """Return events from the history buffer.

        Parameters
        ----------
        event_type:
            If given, filter to only events of this type.  ``None`` returns
            all types.
        last_n:
            If given, return only the most recent *last_n* matching events.

        Returns
        -------
        List[Event]:
            Matching events ordered oldest-first.
        """
        events: List[Event]
        if event_type is None:
            events = list(self._history)
        else:
            events = [e for e in self._history if e.event_type == event_type]

        if last_n is not None and last_n > 0:
            events = events[-last_n:]
        return events

    def clear_history(self) -> None:
        """Remove all events from the history buffer."""
        self._history.clear()

    @property
    def history_size(self) -> int:
        """Return the current number of events stored in the history buffer."""
        return len(self._history)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def subscribed_event_types(self) -> Set[str]:
        """Return the set of event types that have at least one subscriber."""
        return set(self._subscribers.keys())

    def subscriber_count(self, event_type: str) -> int:
        """Return the number of callbacks subscribed to *event_type*."""
        return len(self._subscribers.get(event_type, []))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dispatch(event: Event, callbacks: List[Callable]) -> None:
        """Invoke each callback with *event*.

        Async callables are scheduled on the running event loop (if any);
        sync callables are called directly.
        """
        for cb in callbacks:
            if asyncio.iscoroutinefunction(cb):
                # Schedule on the running loop if available; otherwise skip.
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(cb(event))
                except RuntimeError:
                    # No running loop -- fall back to synchronous
                    # asyncio.run would block, so we create a new loop.
                    asyncio.run(cb(event))
            else:
                cb(event)

    def __repr__(self) -> str:
        n_subs = sum(len(v) for v in self._subscribers.values())
        return (
            f"EventBus(subscribers={n_subs}, "
            f"history_len={len(self._history)}, "
            f"history_max={self._history_size})"
        )
