"""P2P transport over AWDL via Swift helper sidecar."""

import os
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path
import numpy as np

from .._types import MAGIC
from .base import Transport, Connection
from .._utils import get_logger


log = get_logger("p2p")

_OP_SEND = 0x01
_OP_RECV = 0x02
_OP_DISCONNECT = 0x03
_HEADER_FMT = "<4sIII"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_LOG_DIR = Path.home() / ".orchard" / "logs"


def _read_line(sock: socket.socket) -> str:
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = sock.recv(1)
        if not chunk:
            break
        buf += chunk
    return buf.decode().strip()


def _recvall(fd: int, n: int) -> bytes:
    parts = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise ConnectionError("Control socket closed")
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def _connect_unix(path: str, timeout: float = 30.0) -> socket.socket:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(path)
            return sock
        except (FileNotFoundError, ConnectionRefusedError):
            sock.close()
            time.sleep(0.05)
    raise TimeoutError(f"Could not connect to Swift helper at {path}")


def _spawn_helper(args: list[str], log_name: str) -> tuple[subprocess.Popen, Path]:
    from ..swift.compile import ensure_compiled
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = _LOG_DIR / f"{log_name}-{os.getpid()}.log"
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen([str(ensure_compiled()), *args], stderr=log_file)
    return proc, log_path


def _log_tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def _stop_helper(proc: subprocess.Popen, ctrl_path: str) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    if os.path.exists(ctrl_path):
        os.unlink(ctrl_path)


def _parse_found(text: str) -> dict | None:
    parts = text.split(None, 4)
    if len(parts) < 5 or parts[0] != "found":
        return None
    return {
        "name": parts[1],
        "uid": parts[2],
        "expected": parts[3],
        "script": parts[4],
        "hostname": "nearby Mac",
        "started": str(time.time()),
    }


class P2PLiveBrowser:
    def __init__(self) -> None:
        self._ctrl_path = f"/tmp/orchard_discover_{os.getpid()}.sock"
        self._clusters: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._running = True

        self._proc, self._log_path = _spawn_helper(["discover", self._ctrl_path], "discover")
        self._sock = _connect_unix(self._ctrl_path)
        _read_line(self._sock)

        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        self._sock.settimeout(1.0)
        while self._running:
            try:
                text = _read_line(self._sock)
            except socket.timeout:
                continue
            except OSError:
                break
            if not text:
                break
            if text.startswith("lost "):
                with self._lock:
                    self._clusters.pop(text.split()[1], None)
            elif cluster := _parse_found(text):
                with self._lock:
                    self._clusters[cluster["uid"]] = cluster

    def get_clusters(self) -> list[dict]:
        with self._lock:
            return list(self._clusters.values())

    def close(self) -> None:
        self._running = False
        try:
            self._sock.close()
        except OSError:
            pass
        _stop_helper(self._proc, self._ctrl_path)
        self._log_path.unlink(missing_ok=True)


class P2PConnection(Connection):
    def __init__(
        self,
        peer_rank: int,
        ctrl_sock: socket.socket,
        send_lock: threading.Lock,
        data_queue: "RecvQueue",
    ) -> None:
        self._peer_rank = peer_rank
        self._ctrl_sock = ctrl_sock
        self._send_lock = send_lock
        self._data_queue = data_queue

    def send(self, buf: np.ndarray) -> None:
        flat = buf.ravel()
        shape_bytes = struct.pack(f"<{buf.ndim}q", *buf.shape)
        array_header = struct.pack(_HEADER_FMT, MAGIC, flat.nbytes, buf.dtype.num, buf.ndim)
        self.send_raw(array_header + shape_bytes + bytes(memoryview(flat)))

    def recv(self, buf: np.ndarray) -> None:
        payload = self._data_queue.get(self._peer_rank)
        magic, length, _dtype_num, ndim = struct.unpack(_HEADER_FMT, payload[:_HEADER_SIZE])
        if magic != MAGIC:
            raise ValueError(f"Bad magic in P2P recv: {magic!r}")
        offset = _HEADER_SIZE + ndim * 8
        result = np.frombuffer(payload[offset:offset + length], dtype=buf.dtype).reshape(buf.shape)
        np.copyto(buf, result)

    def send_raw(self, data: bytes) -> None:
        relay_header = struct.pack("<BII", _OP_SEND, self._peer_rank, len(data))
        with self._send_lock:
            self._ctrl_sock.sendall(relay_header + data)

    def close(self) -> None:
        pass


class RecvQueue:
    def __init__(self) -> None:
        self._queues: dict[int, list[bytes]] = {}
        self._events: dict[int, threading.Event] = {}
        self._aborted: set[int] = set()
        self._lock = threading.Lock()

    def _ensure(self, peer_rank: int) -> threading.Event:
        if peer_rank not in self._events:
            self._events[peer_rank] = threading.Event()
            self._queues[peer_rank] = []
        return self._events[peer_rank]

    def put(self, peer_rank: int, data: bytes) -> None:
        with self._lock:
            event = self._ensure(peer_rank)
            self._queues[peer_rank].append(data)
            event.set()

    def abort(self, peer_rank: int) -> None:
        with self._lock:
            self._aborted.add(peer_rank)
            self._ensure(peer_rank).set()

    def get(self, peer_rank: int, timeout: float | None = None) -> bytes:
        with self._lock:
            event = self._ensure(peer_rank)

        event.wait(timeout)

        with self._lock:
            if peer_rank in self._aborted:
                raise ConnectionError(f"Peer {peer_rank} disconnected")
            if not self._queues[peer_rank]:
                raise TimeoutError(f"No data from peer {peer_rank}")
            data = self._queues[peer_rank].pop(0)
            if not self._queues[peer_rank]:
                event.clear()
        return data


class P2PTransport(Transport):
    def __init__(
        self,
        cluster_name: str,
        world_size: int,
        is_coordinator: bool = False,
        uid: str = "",
        script_name: str = "",
        timeout: float | None = None,
    ) -> None:
        self._world_size = world_size
        self._connections: dict[int, P2PConnection] = {}
        self._data_queue = RecvQueue()
        self._ctrl_queue = RecvQueue()
        self._disconnected_peers: set[int] = set()
        self._keepalive_running = False
        self._send_lock = threading.Lock()
        self._ctrl_path = f"/tmp/orchard_p2p_{os.getpid()}.sock"

        args = ["mesh", cluster_name, str(world_size), self._ctrl_path]
        if is_coordinator:
            args += ["--coordinator", cluster_name, uid, script_name]
        self._process, self._log_path = _spawn_helper(args, "p2p")
        log.info(f"Started P2P helper (log: {self._log_path})")

        self._ready_event = threading.Event()
        self._ready_line = ""
        try:
            self._ctrl_sock = _connect_unix(self._ctrl_path)
            self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
            self._reader_thread.start()
            self._rank = self._wait_ready(timeout)
        except BaseException:
            _stop_helper(self._process, self._ctrl_path)
            raise
        log.info(f"Rank {self._rank}: P2P transport ready")

    def _wait_ready(self, timeout: float | None) -> int:
        if not self._ready_event.wait(timeout):
            raise TimeoutError(f"Peers did not join within {timeout:.0f}s")
        parts = self._ready_line.split()
        if len(parts) != 2 or parts[0] != "ready":
            raise ConnectionError(
                f"P2P helper stopped before it was ready. Log tail:\n{_log_tail(self._log_path)}"
            )
        return int(parts[1])

    def _read_loop(self) -> None:
        fd = self._ctrl_sock.fileno()
        try:
            while True:
                first = _recvall(fd, 1)
                if first[0] == ord("r"):
                    buf = first
                    while not buf.endswith(b"\n"):
                        buf += _recvall(fd, 1)
                    self._ready_line = buf.decode().strip()
                    self._ready_event.set()
                    continue
                rest = _recvall(fd, 8)
                op = first[0]
                peer_rank, length = struct.unpack("<II", rest)
                if op == _OP_DISCONNECT:
                    log.warning(f"Peer {peer_rank} disconnected (transport notification)")
                    self._disconnected_peers.add(peer_rank)
                    self._data_queue.abort(peer_rank)
                elif op == _OP_RECV and length > 0:
                    payload = _recvall(fd, length)
                    if payload[:4] == MAGIC:
                        self._data_queue.put(peer_rank, payload)
                    else:
                        self._ctrl_queue.put(peer_rank, payload)
        except (ConnectionError, OSError):
            self._ready_event.set()

    def connect(self, peer_rank: int) -> P2PConnection:
        if peer_rank not in self._connections:
            self._connections[peer_rank] = P2PConnection(
                peer_rank, self._ctrl_sock, self._send_lock, self._data_queue
            )
        return self._connections[peer_rank]

    def send_raw(self, peer_rank: int, data: bytes) -> None:
        self.connect(peer_rank).send_raw(data)

    def recv_ctrl(self, peer_rank: int, timeout: float = 30.0) -> bytes:
        return self._ctrl_queue.get(peer_rank, timeout=timeout)

    @property
    def rank(self) -> int:
        return self._rank

    def get_disconnected_peers(self) -> set[int]:
        return set(self._disconnected_peers)

    def start_keepalive(self, interval: float = 0.2) -> None:
        self._keepalive_running = True
        threading.Thread(target=self._keepalive_loop, args=(interval,), daemon=True).start()

    def _keepalive_loop(self, interval: float) -> None:
        peer = 0 if self._rank != 0 else 1
        while self._keepalive_running:
            try:
                self.send_raw(peer, b"PING")
            except (ConnectionError, OSError):
                break
            time.sleep(interval)

    def close(self) -> None:
        self._keepalive_running = False
        self._connections.clear()
        try:
            self._ctrl_sock.close()
        except OSError:
            pass
        _stop_helper(self._process, self._ctrl_path)
        self._log_path.unlink(missing_ok=True)

    @property
    def transport_type(self) -> str:
        return "p2p"
