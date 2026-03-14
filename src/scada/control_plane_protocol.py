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

"""Southbound API messages for the SD-SCADA control plane.

Defines the message types, the canonical :class:`ControlMessage` data class,
and a protocol helper that constructs, serialises, and deserialises control
messages exchanged between the central controller and data-plane agents.
"""

from __future__ import annotations

import enum
import json
import struct
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict


class MessageType(enum.Enum):
    """Types of control-plane messages.

    Attributes:
        STATE_REPORT: Periodic state report from a data-plane agent.
        TASK_ASSIGN: Task assignment from the controller to an agent.
        TASK_MIGRATE: Request to migrate a task between two agents.
        FLOW_INSTALL: SDN flow-rule installation on a switch.
        FLOW_REMOVE: SDN flow-rule removal from a switch.
        HEARTBEAT: Liveness probe between controller and agent.
        ACK: Positive acknowledgement of a prior message.
        NACK: Negative acknowledgement (error / rejection).
        CONFIG_UPDATE: Dynamic configuration push from the controller.
    """

    STATE_REPORT = "state_report"
    TASK_ASSIGN = "task_assign"
    TASK_MIGRATE = "task_migrate"
    FLOW_INSTALL = "flow_install"
    FLOW_REMOVE = "flow_remove"
    HEARTBEAT = "heartbeat"
    ACK = "ack"
    NACK = "nack"
    CONFIG_UPDATE = "config_update"


@dataclass
class ControlMessage:
    """A single control-plane message exchanged on the southbound interface.

    Attributes:
        msg_id: Universally unique message identifier.
        msg_type: The semantic type of this message.
        source: Identifier of the sending entity (controller or agent).
        destination: Identifier of the receiving entity.
        timestamp_us: Simulation time in microseconds when the message was
            created.
        payload: Arbitrary key-value payload specific to the message type.
        sequence_num: Monotonically increasing sequence number used for
            ordering and duplicate detection.
    """

    msg_id: str
    msg_type: MessageType
    source: str
    destination: str
    timestamp_us: int
    payload: Dict[str, Any]
    sequence_num: int


class ControlPlaneProtocol:
    """Factory and codec for :class:`ControlMessage` instances.

    Maintains an internal sequence counter so that every message produced by
    this protocol instance is tagged with a monotonically increasing sequence
    number.

    Example::

        proto = ControlPlaneProtocol()
        msg = proto.create_heartbeat(source="controller")
        raw = proto.serialize(msg)
        restored = proto.deserialize(raw)
        assert restored.msg_id == msg.msg_id
    """

    # 4-byte big-endian length prefix used by the wire format.
    _LENGTH_PREFIX_FMT: str = "!I"
    _LENGTH_PREFIX_SIZE: int = struct.calcsize(_LENGTH_PREFIX_FMT)

    def __init__(self) -> None:
        """Initialise the protocol with a zero sequence counter."""
        self._sequence_num: int = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _next_sequence(self) -> int:
        """Increment and return the next sequence number.

        Returns:
            The new sequence number.
        """
        self._sequence_num += 1
        return self._sequence_num

    @staticmethod
    def _new_msg_id() -> str:
        """Generate a new universally unique message identifier.

        Returns:
            A UUID4 string.
        """
        return str(uuid.uuid4())

    # ------------------------------------------------------------------
    # Message factories
    # ------------------------------------------------------------------

    def create_state_report(
        self, agent_id: str, state: Dict[str, Any]
    ) -> ControlMessage:
        """Create a STATE_REPORT message from a data-plane agent.

        Args:
            agent_id: Identifier of the reporting agent.
            state: Dictionary describing the agent's local state (CPU/GPU
                utilisation, queue depth, running tasks, etc.).

        Returns:
            A fully populated :class:`ControlMessage`.
        """
        return ControlMessage(
            msg_id=self._new_msg_id(),
            msg_type=MessageType.STATE_REPORT,
            source=agent_id,
            destination="controller",
            timestamp_us=state.get("timestamp_us", 0),
            payload=state,
            sequence_num=self._next_sequence(),
        )

    def create_task_assignment(
        self, task: Any, target_node: str
    ) -> ControlMessage:
        """Create a TASK_ASSIGN message from the controller.

        Args:
            task: The task object to assign.  Must expose ``task_id`` and
                ``__dict__`` or be convertible to a dictionary.
            target_node: Identifier of the node that should execute the task.

        Returns:
            A fully populated :class:`ControlMessage`.
        """
        if hasattr(task, "__dict__"):
            task_payload: Dict[str, Any] = {
                k: (v.value if isinstance(v, enum.Enum) else v)
                for k, v in vars(task).items()
            }
        else:
            task_payload = dict(task)

        return ControlMessage(
            msg_id=self._new_msg_id(),
            msg_type=MessageType.TASK_ASSIGN,
            source="controller",
            destination=target_node,
            timestamp_us=task_payload.get("arrival_time_us", 0),
            payload={"task": task_payload},
            sequence_num=self._next_sequence(),
        )

    def create_migration_request(
        self, task_id: str, src: str, dst: str
    ) -> ControlMessage:
        """Create a TASK_MIGRATE message from the controller.

        Args:
            task_id: Identifier of the task to migrate.
            src: Source node (current host of the task).
            dst: Destination node (target host for the task).

        Returns:
            A fully populated :class:`ControlMessage`.
        """
        return ControlMessage(
            msg_id=self._new_msg_id(),
            msg_type=MessageType.TASK_MIGRATE,
            source="controller",
            destination=src,
            timestamp_us=0,
            payload={"task_id": task_id, "src": src, "dst": dst},
            sequence_num=self._next_sequence(),
        )

    def create_flow_install(
        self, switch_id: str, flow_rule: Any
    ) -> ControlMessage:
        """Create a FLOW_INSTALL message for an SDN switch.

        Args:
            switch_id: Identifier of the switch to receive the flow rule.
            flow_rule: The flow rule object.  Must expose ``__dict__`` or be
                convertible to a dictionary.

        Returns:
            A fully populated :class:`ControlMessage`.
        """
        if hasattr(flow_rule, "__dict__"):
            rule_payload: Dict[str, Any] = {
                k: (v.value if isinstance(v, enum.Enum) else v)
                for k, v in vars(flow_rule).items()
            }
        else:
            rule_payload = dict(flow_rule)

        return ControlMessage(
            msg_id=self._new_msg_id(),
            msg_type=MessageType.FLOW_INSTALL,
            source="controller",
            destination=switch_id,
            timestamp_us=0,
            payload={"flow_rule": rule_payload},
            sequence_num=self._next_sequence(),
        )

    def create_heartbeat(self, source: str) -> ControlMessage:
        """Create a HEARTBEAT liveness probe.

        Args:
            source: Identifier of the entity sending the heartbeat
                (controller or agent).

        Returns:
            A fully populated :class:`ControlMessage`.
        """
        return ControlMessage(
            msg_id=self._new_msg_id(),
            msg_type=MessageType.HEARTBEAT,
            source=source,
            destination="*",
            timestamp_us=0,
            payload={},
            sequence_num=self._next_sequence(),
        )

    # ------------------------------------------------------------------
    # Serialisation / deserialisation
    # ------------------------------------------------------------------

    def serialize(self, msg: ControlMessage) -> bytes:
        """Serialise a :class:`ControlMessage` to a length-prefixed JSON blob.

        The wire format is a 4-byte big-endian length prefix followed by a
        UTF-8 encoded JSON body.

        Args:
            msg: The control message to serialise.

        Returns:
            The serialised bytes.
        """
        body: Dict[str, Any] = {
            "msg_id": msg.msg_id,
            "msg_type": msg.msg_type.value,
            "source": msg.source,
            "destination": msg.destination,
            "timestamp_us": msg.timestamp_us,
            "payload": msg.payload,
            "sequence_num": msg.sequence_num,
        }
        json_bytes: bytes = json.dumps(body, default=str).encode("utf-8")
        length_prefix: bytes = struct.pack(self._LENGTH_PREFIX_FMT, len(json_bytes))
        return length_prefix + json_bytes

    def deserialize(self, data: bytes) -> ControlMessage:
        """Deserialise a length-prefixed JSON blob into a :class:`ControlMessage`.

        Args:
            data: Raw bytes produced by :meth:`serialize`.

        Returns:
            The reconstructed :class:`ControlMessage`.

        Raises:
            ValueError: If *data* is too short or the JSON body is malformed.
        """
        if len(data) < self._LENGTH_PREFIX_SIZE:
            raise ValueError(
                f"Data too short: expected at least {self._LENGTH_PREFIX_SIZE} "
                f"bytes, got {len(data)}"
            )

        (body_length,) = struct.unpack(
            self._LENGTH_PREFIX_FMT, data[: self._LENGTH_PREFIX_SIZE]
        )
        json_bytes: bytes = data[self._LENGTH_PREFIX_SIZE : self._LENGTH_PREFIX_SIZE + body_length]

        if len(json_bytes) < body_length:
            raise ValueError(
                f"Incomplete message body: expected {body_length} bytes, "
                f"got {len(json_bytes)}"
            )

        body: Dict[str, Any] = json.loads(json_bytes.decode("utf-8"))

        return ControlMessage(
            msg_id=body["msg_id"],
            msg_type=MessageType(body["msg_type"]),
            source=body["source"],
            destination=body["destination"],
            timestamp_us=body["timestamp_us"],
            payload=body["payload"],
            sequence_num=body["sequence_num"],
        )

    def get_message_size_bytes(self, msg: ControlMessage) -> int:
        """Return the on-the-wire size of *msg* in bytes.

        This accounts for both the length prefix and the JSON body, and is
        useful for tracking control-plane communication overhead.

        Args:
            msg: The control message to measure.

        Returns:
            Total wire size in bytes.
        """
        return len(self.serialize(msg))

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"ControlPlaneProtocol(sequence_num={self._sequence_num})"
