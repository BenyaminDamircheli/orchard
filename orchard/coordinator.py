"""Coordinator server and worker clients for fault tolerance."""

import os
import socket
import threading
import time
from .control import MsgType, send_msg, recv_msg, encode_ctrl, decode_ctrl
from .membership import Membership
from .stats import NodeStats, StatsBoard
from ._utils import get_logger, configure_socket

log = get_logger("coordinator")

_HEARTBEAT_INTERVAL = 2.0
_HEARTBEAT_TIMEOUT = 60.0
_REFORM_TIMEOUT = 15.0


class _CoordinatorBase(StatsBoard):
    def __init__(self, world_size: int) -> None:
        super().__init__(world_size)
        self._running = True
        self._last_heartbeat: dict[int, float] = {}
        self._reforms: dict[int, tuple[threading.Event, set[int]]] = {}

    def _on_heartbeat(self, rank: int, payload: dict) -> None:
        with self._lock:
            self._last_heartbeat[rank] = time.monotonic()
        self.record(
            rank,
            step=payload.get("step"),
            loss=payload.get("loss"),
            sync_ms=payload.get("sync_ms"),
            hostname=payload.get("hostname"),
        )

    def _on_reform_ack(self, rank: int, epoch: int) -> None:
        with self._lock:
            reform = self._reforms.get(epoch)
            if reform is None:
                return
            event, pending = reform
            pending.discard(rank)
            if not pending:
                event.set()

    def _expired_ranks(self) -> list[int]:
        now = time.monotonic()
        with self._lock:
            return [
                r for r in self._live_ranks
                if r in self._last_heartbeat and now - self._last_heartbeat[r] > _HEARTBEAT_TIMEOUT
            ]

    def _remove_node(self, rank: int) -> None:
        with self._lock:
            live = self._mark_dead(rank)
            if live is None:
                return
            self._last_heartbeat.pop(rank, None)
            epoch = self._epoch
            addr_map = self._addr_map_for(live)
        membership = Membership(epoch=epoch, live_ranks=live, addr_map=addr_map)
        log.info(f"Epoch {epoch}: live_ranks={live}")
        self._run_reform(membership)

    def _run_reform(self, membership: Membership) -> None:
        event = threading.Event()
        pending = set(self._ack_ranks(membership))
        if not pending:
            event.set()
        with self._lock:
            self._reforms[membership.epoch] = (event, pending)
        self._send_membership(membership)
        if event.wait(timeout=_REFORM_TIMEOUT):
            self._send_reform_complete(membership)
            log.info(f"Epoch {membership.epoch}: reform complete")
        else:
            log.warning(f"Epoch {membership.epoch}: reform timed out waiting for ACKs")
        with self._lock:
            self._reforms.pop(membership.epoch, None)

    def _addr_map_for(self, live: tuple[int, ...]) -> dict[int, str]:
        return {}

    def _ack_ranks(self, membership: Membership) -> list[int]:
        return list(membership.live_ranks)

    def _send_membership(self, membership: Membership) -> None:
        raise NotImplementedError

    def _send_reform_complete(self, membership: Membership) -> None:
        raise NotImplementedError

    def close(self) -> None:
        self._running = False


class CoordinatorServer(_CoordinatorBase):
    def __init__(
        self,
        host: str,
        port: int,
        world_size: int,
        addr_map: dict[int, str],
    ) -> None:
        super().__init__(world_size)
        self._addr_map = dict(addr_map)
        self._script_content = ""
        self._script_name = ""
        self._worker_socks: dict[int, socket.socket] = {}
        self._send_lock = threading.Lock()

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        configure_socket(self._sock, tcp=True)
        self._sock.bind((host, port))
        self._sock.listen(world_size + 4)
        self._sock.settimeout(1.0)

        threading.Thread(target=self._accept_loop, daemon=True).start()
        threading.Thread(target=self._monitor_loop, daemon=True).start()
        log.info(f"Coordinator listening on {host}:{port}")

    def set_script(self, path: str) -> None:
        self._script_name = os.path.basename(path)
        with open(path) as f:
            self._script_content = f.read()

    def _send(self, sock: socket.socket, msg_type: MsgType, payload: dict) -> bool:
        try:
            with self._send_lock:
                send_msg(sock, msg_type, payload)
            return True
        except (ConnectionError, OSError):
            return False

    def _accept_loop(self) -> None:
        while self._running:
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            configure_socket(conn, tcp=True)
            conn.settimeout(5.0)
            threading.Thread(target=self._handle_worker, args=(conn,), daemon=True).start()

    def _handle_worker(self, conn: socket.socket) -> None:
        rank = -1
        try:
            msg_type, payload = recv_msg(conn)
            if msg_type != MsgType.HEARTBEAT:
                return
            rank = payload["rank"]
            with self._lock:
                self._worker_socks[rank] = conn
            self._on_heartbeat(rank, payload)
            self._send(conn, MsgType.HEARTBEAT_ACK, {"epoch": self._epoch})
            log.info(f"Worker {rank} connected ({payload.get('hostname', '?')})")

            conn.settimeout(10.0)
            while self._running:
                msg_type, payload = recv_msg(conn)
                if msg_type == MsgType.HEARTBEAT:
                    self._on_heartbeat(rank, payload)
                    self._send(conn, MsgType.HEARTBEAT_ACK, {"epoch": self._epoch})
                elif msg_type == MsgType.SCRIPT_REQUEST:
                    self._send(conn, MsgType.SCRIPT_RESPONSE, {
                        "name": self._script_name,
                        "content": self._script_content,
                    })
                elif msg_type == MsgType.REFORM_ACK:
                    self._on_reform_ack(rank, payload["epoch"])
        except (ConnectionError, OSError, socket.timeout):
            pass
        finally:
            with self._lock:
                if rank >= 0 and self._worker_socks.get(rank) is conn:
                    self._worker_socks.pop(rank, None)
            conn.close()

    def _live_socks(self, ranks) -> dict[int, socket.socket]:
        with self._lock:
            return {r: s for r, s in self._worker_socks.items() if r in ranks}

    def _monitor_loop(self) -> None:
        while self._running:
            time.sleep(_HEARTBEAT_INTERVAL)
            for rank in self._expired_ranks():
                log.warning(f"Node {rank} missed heartbeat — removing")
                self._remove_node(rank)
            stats = self.snapshot()
            for sock in self._live_socks(stats["live_ranks"]).values():
                self._send(sock, MsgType.STATS_UPDATE, stats)

    def _remove_node(self, rank: int) -> None:
        with self._lock:
            self._worker_socks.pop(rank, None)
        super()._remove_node(rank)

    def _addr_map_for(self, live: tuple[int, ...]) -> dict[int, str]:
        return {r: self._addr_map[r] for r in live if r in self._addr_map}

    def _send_membership(self, membership: Membership) -> None:
        payload = {
            "epoch": membership.epoch,
            "live_ranks": list(membership.live_ranks),
            "addr_map": membership.addr_map,
        }
        for rank, sock in self._live_socks(membership.live_ranks).items():
            if not self._send(sock, MsgType.MEMBERSHIP_UPDATE, payload):
                log.warning(f"Failed to send membership update to rank {rank}")

    def _send_reform_complete(self, membership: Membership) -> None:
        for sock in self._live_socks(membership.live_ranks).values():
            self._send(sock, MsgType.REFORM_COMPLETE, {"epoch": membership.epoch})

    def close(self) -> None:
        super().close()
        self._sock.close()


class P2PCoordinatorServer(_CoordinatorBase):
    def __init__(self, world_size: int, transport: "HybridTransport") -> None:
        super().__init__(world_size)
        self._transport = transport
        self._local_worker: "P2PWorkerClient | None" = None
        self.record(0, hostname=os.environ.get("ORCHARD_HOSTNAME", socket.gethostname()))

        threading.Thread(target=self._recv_loop, daemon=True).start()
        threading.Thread(target=self._monitor_loop, daemon=True).start()

    def set_local_worker(self, worker: "P2PWorkerClient") -> None:
        self._local_worker = worker

    def _remote_ranks(self, ranks=None) -> list[int]:
        with self._lock:
            ranks = self._live_ranks if ranks is None else ranks
            return [r for r in ranks if r != 0]

    def _send_all(self, msg: bytes, ranks=None) -> list[int]:
        failed = []
        for rank in self._remote_ranks(ranks):
            try:
                self._transport.send_raw(rank, msg)
            except (ConnectionError, OSError):
                failed.append(rank)
        return failed

    def _recv_loop(self) -> None:
        while self._running:
            for rank in self._remote_ranks():
                self._drain(rank)

    def _drain(self, rank: int) -> None:
        while True:
            try:
                raw = self._transport.recv_ctrl(rank, timeout=0.1)
                if raw == b"PING":
                    continue
                msg_type, payload = decode_ctrl(raw)
            except TimeoutError:
                return
            except (ConnectionError, OSError, ValueError) as e:
                log.warning(f"P2P coord recv error from rank {rank}: {e}")
                return
            if msg_type == MsgType.HEARTBEAT:
                if payload.get("data_plane_failure"):
                    log.warning(f"P2P node {rank} reported data plane failure")
                self._on_heartbeat(rank, payload)
            elif msg_type == MsgType.REFORM_ACK:
                self._on_reform_ack(rank, payload["epoch"])

    def _monitor_loop(self) -> None:
        while self._running:
            time.sleep(1.0)
            disconnected = self._transport.get_disconnected_peers()
            for rank in self._remote_ranks():
                if rank in disconnected:
                    log.warning(f"P2P node {rank} disconnected — removing")
                    self._remove_node(rank)
            for rank in self._expired_ranks():
                if rank != 0:
                    log.warning(f"P2P node {rank} heartbeat timeout — removing")
                    self._remove_node(rank)
            self._send_all(encode_ctrl(MsgType.STATS_UPDATE, self.snapshot()))

    def _ack_ranks(self, membership: Membership) -> list[int]:
        return [r for r in membership.live_ranks if r != 0]

    def _send_membership(self, membership: Membership) -> None:
        msg = encode_ctrl(MsgType.MEMBERSHIP_UPDATE, {
            "epoch": membership.epoch,
            "live_ranks": list(membership.live_ranks),
            "addr_map": membership.addr_map,
        })
        for rank in self._send_all(msg, membership.live_ranks):
            log.warning(f"Failed to send membership update to rank {rank}")
        if self._local_worker is not None:
            self._local_worker._on_membership(membership)

    def _send_reform_complete(self, membership: Membership) -> None:
        self._send_all(encode_ctrl(MsgType.REFORM_COMPLETE, {"epoch": membership.epoch}), membership.live_ranks)
        if self._local_worker is not None:
            self._local_worker._on_reform_complete(membership.epoch)


class _WorkerBase:
    def __init__(self, rank: int) -> None:
        self._rank = rank
        self._hostname = os.environ.get("ORCHARD_HOSTNAME", socket.gethostname())
        self._running = True
        self._lock = threading.Lock()
        self.stats = NodeStats()
        self._cluster_stats: dict | None = None
        self._pending_membership: Membership | None = None
        self._membership_event = threading.Event()
        self._reform_complete: dict[int, threading.Event] = {}

    def _heartbeat_payload(self, **extra) -> dict:
        return {"rank": self._rank, "ts": time.time(), "hostname": self._hostname, **self.stats.snapshot(), **extra}

    def _dispatch(self, msg_type: MsgType, payload: dict) -> None:
        if msg_type == MsgType.STATS_UPDATE:
            with self._lock:
                self._cluster_stats = payload
        elif msg_type == MsgType.MEMBERSHIP_UPDATE:
            self._on_membership(Membership(
                epoch=payload["epoch"],
                live_ranks=tuple(payload["live_ranks"]),
                addr_map=payload.get("addr_map", {}),
            ))
        elif msg_type == MsgType.REFORM_COMPLETE:
            self._on_reform_complete(payload["epoch"])

    def _on_membership(self, membership: Membership) -> None:
        with self._lock:
            self._pending_membership = membership
            self._reform_complete[membership.epoch] = threading.Event()
        self._membership_event.set()

    def _on_reform_complete(self, epoch: int) -> None:
        with self._lock:
            event = self._reform_complete.get(epoch)
        if event:
            event.set()

    def set_stats(self, **fields) -> None:
        self.stats.update(**fields)

    def get_cluster_stats(self) -> dict | None:
        with self._lock:
            return self._cluster_stats

    def get_pending_membership(self) -> Membership | None:
        with self._lock:
            return self._pending_membership

    def wait_reform_complete(self, epoch: int, timeout: float = _REFORM_TIMEOUT) -> bool:
        with self._lock:
            event = self._reform_complete.get(epoch)
        if event is None:
            return True
        result = event.wait(timeout)
        with self._lock:
            self._pending_membership = None
            self._reform_complete.pop(epoch, None)
        return result

    def wait_for_membership(self, timeout: float = 30.0) -> None:
        self._membership_event.wait(timeout)

    def report_failure(self) -> None:
        pass

    def close(self) -> None:
        self._running = False


class WorkerClient(_WorkerBase):
    def __init__(self, coordinator_host: str, coordinator_port: int, rank: int) -> None:
        super().__init__(rank)
        self._send_lock = threading.Lock()
        self._script_response: dict | None = None
        self._script_event = threading.Event()
        self._sock = self._connect(coordinator_host, coordinator_port)

        threading.Thread(target=self._heartbeat_loop, daemon=True).start()
        threading.Thread(target=self._recv_loop, daemon=True).start()

    def _connect(self, host: str, port: int, timeout: float = 30.0) -> socket.socket:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                configure_socket(sock, tcp=True)
                sock.settimeout(10.0)
                sock.connect((host, port))
                send_msg(sock, MsgType.HEARTBEAT, self._heartbeat_payload())
                recv_msg(sock)
                return sock
            except OSError:
                sock.close()
                time.sleep(0.1)
        raise TimeoutError(f"Could not connect to coordinator at {host}:{port}")

    def _send(self, msg_type: MsgType, payload: dict) -> None:
        with self._send_lock:
            send_msg(self._sock, msg_type, payload)

    def _heartbeat_loop(self) -> None:
        while self._running:
            time.sleep(_HEARTBEAT_INTERVAL)
            try:
                self._send(MsgType.HEARTBEAT, self._heartbeat_payload())
            except (ConnectionError, OSError):
                log.warning("Lost connection to coordinator")
                break

    def _recv_loop(self) -> None:
        try:
            while self._running:
                msg_type, payload = recv_msg(self._sock)
                if msg_type == MsgType.SCRIPT_RESPONSE:
                    self._script_response = payload
                    self._script_event.set()
                else:
                    self._dispatch(msg_type, payload)
        except (ConnectionError, OSError, socket.timeout):
            log.warning("Control connection lost")
            self._membership_event.set()

    def ack_reform(self, epoch: int) -> None:
        try:
            self._send(MsgType.REFORM_ACK, {"rank": self._rank, "epoch": epoch})
        except (ConnectionError, OSError):
            pass

    def fetch_script(self, timeout: float = 10.0) -> tuple[str, str]:
        self._script_event.clear()
        self._send(MsgType.SCRIPT_REQUEST, {})
        if not self._script_event.wait(timeout):
            raise TimeoutError("No script response from coordinator")
        return self._script_response["name"], self._script_response["content"]

    def close(self) -> None:
        super().close()
        try:
            self._sock.close()
        except OSError:
            pass


class P2PWorkerClient(_WorkerBase):
    def __init__(self, transport: "HybridTransport", rank: int) -> None:
        super().__init__(rank)
        self._transport = transport
        self._last_coordinator_contact = time.monotonic()
        self.coordinator_alive = True

        if rank != 0:
            threading.Thread(target=self._heartbeat_loop, daemon=True).start()
            threading.Thread(target=self._recv_loop, daemon=True).start()

    def _send(self, msg_type: MsgType, payload: dict) -> None:
        self._transport.send_raw(0, encode_ctrl(msg_type, payload))

    def _heartbeat_loop(self) -> None:
        while self._running:
            time.sleep(_HEARTBEAT_INTERVAL)
            try:
                self._send(MsgType.HEARTBEAT, self._heartbeat_payload())
            except (ConnectionError, OSError):
                break

    def _recv_loop(self) -> None:
        while self._running:
            if time.monotonic() - self._last_coordinator_contact > 10.0:
                self.coordinator_alive = False
                log.warning("Coordinator disconnected")
                break
            try:
                raw = self._transport.recv_ctrl(0, timeout=1.0)
            except (TimeoutError, ConnectionError, OSError):
                continue
            self._last_coordinator_contact = time.monotonic()
            if raw == b"PING":
                continue
            try:
                self._dispatch(*decode_ctrl(raw))
            except ValueError:
                continue

    def ack_reform(self, epoch: int) -> None:
        if self._rank == 0:
            return
        try:
            self._send(MsgType.REFORM_ACK, {"rank": self._rank, "epoch": epoch})
        except (ConnectionError, OSError):
            pass

    def report_failure(self) -> None:
        try:
            self._send(MsgType.HEARTBEAT, self._heartbeat_payload(data_plane_failure=True))
        except (ConnectionError, OSError):
            pass
