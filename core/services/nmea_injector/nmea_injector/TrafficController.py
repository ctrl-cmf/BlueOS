#!/usr/bin/python

import asyncio
import re
from enum import Enum
from typing import Annotated, Dict, Iterable, List, Optional, Tuple, Union

import pynmea2
from commonwealth.mavlink_comm.MavlinkComm import MavlinkMessenger
from commonwealth.settings.manager import PydanticManager
from loguru import logger
from nmea_injector.exceptions import UnsupportedSocketKind
from nmea_injector.MavlinkNMEA import MavlinkGpsInput, parse_mavlink_from_sentence
from nmea_injector.settings import NmeaInjectorSettingsSpecV1, SettingsV1
from pydantic import BaseModel, Field

LINE_BREAK = re.compile(rb"\r\n|\r|\n")
# NMEA sentences are at most 82 characters long, so a longer unfinished line is not a sentence
MAX_PENDING_BYTES = 1024


def split_lines(data: bytes) -> List[bytes]:
    return [line for line in LINE_BREAK.split(data) if line]


class NmeaLineBuffer:
    """Turns a TCP byte stream into complete lines, keeping the unfinished last line for the next read."""

    def __init__(self) -> None:
        self._pending = b""

    def feed(self, data: bytes) -> List[bytes]:
        *complete, self._pending = LINE_BREAK.split(self._pending + data)
        if len(self._pending) > MAX_PENDING_BYTES:
            logger.debug(f"Dropped {len(self._pending)} bytes without a line break.")
            self._pending = b""
        return [line for line in complete if line]

    def flush(self) -> List[bytes]:
        lines = split_lines(self._pending)
        self._pending = b""
        return lines


def forward_lines(lines: Iterable[bytes], mavlink2rest: MavlinkMessenger) -> None:
    """Forward every line that holds a supported sentence. Anything else is dropped, so bad input never
    raises into the asyncio transport, which would close the connection."""
    for line in lines:
        try:
            message = line.decode()
            mavlink_package = TrafficController.parse_mavlink_package(message)
        except (AttributeError, TypeError, ValueError) as error:
            logger.debug(f"Dropped NMEA line {line!r}: {error!r}")
            continue
        logger.info(f"Message received for component {mavlink2rest.component_id}: {message}")
        asyncio.create_task(TrafficController.forward_message(mavlink_package, mavlink2rest))
        logger.info("Successfully forwarded mavlink coordinates package.")


class SocketKind(str, Enum):
    """Available server sockets"""

    UDP = "UDP"
    TCP = "TCP"


class NMEASocket(BaseModel):
    """NMEA server socket.
    Serializable model containing the necessary information (network and mavlink-wise) used to specify a socket."""

    kind: SocketKind
    port: Annotated[int, Field(gt=1023, lt=65536)]
    component_id: Annotated[int, Field(gt=25, lt=250)]

    def __str__(self) -> str:
        return f"{self.kind}:{self.port}"

    def __hash__(self) -> int:
        return hash(str(self))

    @staticmethod
    def from_settings_spec(settings_spec: NmeaInjectorSettingsSpecV1) -> "NMEASocket":
        return NMEASocket(
            kind=settings_spec.kind,
            port=settings_spec.port,
            component_id=settings_spec.component_id,
        )

    def to_settings_spec(self) -> NmeaInjectorSettingsSpecV1:
        return NmeaInjectorSettingsSpecV1(
            kind=self.kind,
            port=self.port,
            component_id=self.component_id,
        )


class TcpNmeaProtocol(asyncio.Protocol):
    """Protocol class used to interface with Python's TCP Transport API."""

    def __init__(self, component_id: int) -> None:
        self.mavlink2rest = MavlinkMessenger()
        self.mavlink2rest.set_component_id(component_id)
        self.line_buffer = NmeaLineBuffer()

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        """Behavior when a new connection is stablished."""
        logger.debug(f"New TCP connection with {transport.get_extra_info('peername')}.")
        self.transport = transport

    def data_received(self, data: bytes) -> None:
        """What happens when data is received from a client socket."""
        forward_lines(self.line_buffer.feed(data), self.mavlink2rest)

    def connection_lost(self, exc: Optional[Exception]) -> None:
        """A sender that closes right after its last sentence may not have ended it with a line break."""
        forward_lines(self.line_buffer.flush(), self.mavlink2rest)


class UdpNmeaProtocol(asyncio.DatagramProtocol):
    def __init__(self, component_id: int) -> None:
        self.mavlink2rest = MavlinkMessenger()
        self.mavlink2rest.set_component_id(component_id)

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        """Behavior when a new connection is stablished."""
        logger.debug(f"New UDP connection with {transport.get_extra_info('peername')}.")
        self.transport = transport

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        """What happens when data is received from a client socket."""
        forward_lines(split_lines(data), self.mavlink2rest)


class TrafficController:
    """Responsible for managing NMEA server sockets and traffic NMEA data between them and the Mavlink channel."""

    def __init__(self) -> None:
        self._socks: Dict[NMEASocket, Union[asyncio.AbstractServer, asyncio.BaseTransport]] = {}
        self._settings_manager = PydanticManager("nmea-injector", SettingsV1)

    async def load_socks_from_settings(self) -> None:
        self._settings_manager.load()
        for nmea_settings_spec in self._settings_manager.settings.specs:
            await self.add_sock(NMEASocket.from_settings_spec(nmea_settings_spec))

    def get_socks(self) -> List[NMEASocket]:
        """Retrieve information about available server sockets."""
        return list(self._socks)

    async def add_sock(self, sock: NMEASocket) -> None:
        """Open a new network server socket and asynchronously wait for connections to arrive."""
        loop = asyncio.get_running_loop()
        server_socket: Union[asyncio.AbstractServer, asyncio.BaseTransport]
        if sock.kind == SocketKind.TCP:
            server_socket = await loop.create_server(lambda: TcpNmeaProtocol(sock.component_id), "0.0.0.0", sock.port)
        elif sock.kind == SocketKind.UDP:
            server_socket, _ = await loop.create_datagram_endpoint(
                lambda: UdpNmeaProtocol(sock.component_id), local_addr=("0.0.0.0", sock.port)
            )
        else:
            raise UnsupportedSocketKind(f"Got {sock.kind}. Expected one of: {[kind.value for kind in SocketKind]}.")
        self._socks[sock] = server_socket
        settings_spec = sock.to_settings_spec()
        if settings_spec not in self._settings_manager.settings.specs:
            self._settings_manager.settings.specs.append(settings_spec)
            self._settings_manager.save()
        logger.debug(f"Added new sock: {sock}.")

    def remove_sock(self, sock: NMEASocket) -> None:
        """Remove existing socket."""
        server_socket = self._socks.pop(sock, None)
        if server_socket is None:
            raise ValueError(f"Socket {sock} does not exist.")
        server_socket.close()
        self._settings_manager.settings.specs.remove(sock.to_settings_spec())
        self._settings_manager.save()
        logger.debug(f"Removed sock. Socks now: {self.get_socks()}.")

    @staticmethod
    def parse_mavlink_package(nmea_msg: str) -> MavlinkGpsInput:
        """Transform NMEA message into proper Mavlink GPS_INPUT package."""
        nmea_sentence = pynmea2.parse(nmea_msg)
        return parse_mavlink_from_sentence(nmea_sentence)

    @staticmethod
    async def forward_message(message: MavlinkGpsInput, mavlink2rest: MavlinkMessenger) -> None:
        """Forward Mavlink message package to Mavlink2Rest, on the specified component ID."""
        await mavlink2rest.send_mavlink_message(message.model_dump())

    def __del__(self) -> None:
        for server_socket in self._socks.values():
            server_socket.close()
