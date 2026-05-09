"""Initialization paths for orchard.init()."""

import os


def _init_cluster(cluster: str, ws: int, timeout: float) -> None:
    import orchard
    from .cluster import _discover_peers
    from .store.tcp_store import TCPStore
    from .group import Group
    from .comm import Communicator
    from .coordinator import CoordinatorServer, WorkerClient
    from ._types import TransportType, DEFAULT_BASE_PORT

    my_rank, peers, _zc = _discover_peers(cluster, ws, timeout)
    orchard.rank = my_rank
    orchard.world_size = ws
    coord_host = peers[0]["host"]
    store = TCPStore(
        rank=my_rank,
        world_size=ws,
        host=coord_host,
        port=DEFAULT_BASE_PORT - 199,
    )
    group = Group(my_rank, ws, store, TransportType.TCP)

    coord_port = DEFAULT_BASE_PORT - 198
    if my_rank == 0:
        addr_map = {r: peers[r]["host"] for r in range(ws)}
        orchard._coordinator = CoordinatorServer(coord_host, coord_port, ws, addr_map)
        script_path = os.environ.get("ORCHARD_SCRIPT")
        if script_path and os.path.exists(script_path):
            orchard._coordinator.set_script(script_path)

    worker_client = WorkerClient(coord_host, coord_port, my_rank)
    orchard._worker_client = worker_client
    orchard._comm = Communicator(group, worker_client)
    _init_packer()


def _init_p2p(cluster: str, ws: int, timeout: float) -> None:
    import orchard
    from .transport.hybrid import HybridTransport
    from .group import Group
    from .comm import Communicator
    from .coordinator import P2PCoordinatorServer, P2PWorkerClient
    from .control import MsgType, encode_ctrl, decode_ctrl

    is_coord = os.environ.get("ORCHARD_IS_COORDINATOR") == "1"
    uid = os.environ.get("ORCHARD_P2P_UID", "")
    script = os.environ.get("ORCHARD_SCRIPT", "")
    script_name = os.path.basename(script) if script else ""

    transport = HybridTransport.create_standalone(
        cluster, ws,
        is_coordinator=is_coord,
        uid=uid,
        script_name=script_name,
    )
    orchard.rank = transport.rank
    orchard.world_size = ws

    if ws > 1 and not os.environ.get("ORCHARD_NO_WIFI"):
        transport._try_wifi_upgrade()

    if ws > 1:
        _distribute_script(orchard, transport, script, ws, encode_ctrl, decode_ctrl, MsgType)

    if orchard.rank == 0:
        orchard._coordinator = P2PCoordinatorServer(ws, transport)

    worker = P2PWorkerClient(transport, orchard.rank)
    orchard._worker_client = worker

    if orchard.rank == 0 and orchard._coordinator is not None:
        orchard._coordinator.set_local_worker(worker)

    group = Group(orchard.rank, ws, store=None, transport=transport)
    orchard._comm = Communicator(group, worker)
    _init_packer()

    if not transport._upgraded:
        transport.start_keepalive()


def _distribute_script(orchard, transport, script, ws, encode_ctrl, decode_ctrl, MsgType):
    if orchard.rank == 0 and script and os.path.exists(script):
        with open(script) as f:
            content = f.read()
        msg = encode_ctrl(MsgType.SCRIPT_RESPONSE, {
            "name": os.path.basename(script),
            "content": content,
        })
        for r in range(1, ws):
            transport.send_raw(r, msg)
    elif orchard.rank != 0:
        raw = transport.recv_ctrl(0)
        msg_type, payload = decode_ctrl(raw)
        if msg_type != MsgType.SCRIPT_RESPONSE:
            raise ValueError(f"Expected script, got {msg_type}")
        orchard._received_script = (payload["name"], payload["content"])


def _init_packer() -> None:
    import orchard
    from .mlx_comm import _GradientPacker
    orchard._packer = _GradientPacker()
