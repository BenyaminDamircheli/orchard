"""Orchard CLI."""

import argparse
import atexit
import logging
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from rich.console import Console
from ._banner import PALETTE, header_line, print_banner


_ADJECTIVES = ["swift", "calm", "bold", "warm", "bright", "keen", "vast", "pure", "fair", "deep"]
_NOUNS = ["oak", "pine", "elm", "ash", "bay", "fern", "moss", "reed", "sage", "vale"]

console = Console(stderr=True)


def _generate_name() -> str:
    import random
    return f"{random.choice(_ADJECTIVES)}-{random.choice(_NOUNS)}"


def _sysctl(key: str) -> str | None:
    try:
        r = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _get_system_info() -> dict:
    info = {"hostname": platform.node()}
    if platform.system() == "Darwin":
        info["os"] = f"macOS {platform.mac_ver()[0]}"
        info["chip"] = _sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown"
        memsize = _sysctl("hw.memsize")
        if memsize and memsize.isdigit():
            info["memory"] = f"{int(memsize) / (1024**3):.0f} GB"
    else:
        info["os"] = platform.platform()
    info["python"] = platform.python_version()
    return info


def _load_main(script: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("worker_module", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "main", None) or getattr(module, "worker", None)
    if fn is None:
        console.print(f"  [{PALETTE['bad']}]{script} must define a main() function[/]")
        sys.exit(1)
    return fn


def _register_cleanup() -> None:
    import orchard

    def _cleanup():
        if orchard._comm is not None:
            try:
                orchard._comm.group.destroy()
            except Exception:
                pass

    atexit.register(_cleanup)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))


def _transport_name() -> str:
    return os.environ.get("ORCHARD_TRANSPORT", "p2p")


def _data_plane_label() -> str:
    import orchard
    transport = orchard._comm.group.transport if orchard._comm else None
    upgraded = getattr(transport, "upgraded", None)
    if upgraded is None:
        return "tcp data plane"
    return "wifi data plane" if upgraded else "awdl data plane"


def _print_data_plane() -> None:
    label = _data_plane_label()
    if label.startswith("awdl"):
        console.print(f"  [{PALETTE['warn']}]●[/] [bold]awdl[/]  [dim]peer-to-peer link, no shared Wi-Fi needed[/]")
    else:
        console.print(f"  [{PALETTE['ok']}]●[/] [bold]{label.split()[0]}[/]  [dim]direct TCP over the local network[/]")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _train(worker_fn, args, get_state, *, cluster: str, uid: str, rank: int | None, role: str, data_plane: str) -> None:
    logging.disable(logging.NOTSET)
    if args.logs:
        worker_fn()
        return

    from .ui.dashboard import run_dashboard
    app = run_dashboard(
        worker_fn, get_state,
        cluster=cluster, uid=uid, rank=rank, role=role, data_plane=data_plane,
    )
    if app.training_error is not None:
        console.print(f"\n  [{PALETTE['bad']}]training failed:[/] {app.training_error}\n")
        console.print(app.training_trace, markup=False, highlight=False)
        sys.exit(1)


def _quiet_unless_logs(args) -> None:
    if not args.logs:
        from .ui.dashboard import quiet_progress_bars
        quiet_progress_bars()


def cmd_run(args):
    import orchard
    from .stats import StatsBoard

    _quiet_unless_logs(args)
    worker_fn = _load_main(args.script)
    name = os.path.basename(args.script)
    console.print(header_line(name, dim_extra="single device"))

    board = StatsBoard(world_size=1)
    board.record(0, hostname=platform.node())
    orchard._coordinator = board

    _train(worker_fn, args, board.snapshot, cluster=name, uid="local", rank=0, role="single device", data_plane="local")


def cmd_start(args):
    import orchard
    from .cluster import generate_uid

    _quiet_unless_logs(args)
    if args.n < 2:
        console.print(f"  [{PALETTE['bad']}]-n must be at least 2. Use [bold]orchard run[/] for one device.[/]")
        sys.exit(2)

    name = args.name or _generate_name()
    uid = generate_uid()
    worker_fn = _load_main(args.script)
    transport = _transport_name()

    console.print(header_line(f"{name}  [{PALETTE['id']}]{uid}[/]", dim_extra=os.path.basename(args.script)))
    console.print()

    logging.disable(logging.CRITICAL)
    _register_cleanup()

    os.environ["ORCHARD_SCRIPT"] = os.path.abspath(args.script)
    os.environ["ORCHARD_IS_COORDINATOR"] = "1"
    os.environ["ORCHARD_P2P_UID"] = uid

    zc = None
    if transport == "tcp":
        from .cluster import advertise_cluster
        zc, _ = advertise_cluster(name=name, uid=uid, expected=args.n, mode="open", script=args.script)

    others = args.n - 1
    waiting = (
        f"[bold]waiting for {_plural(others, 'more Mac')}[/]  "
        f"[dim]run [/][bold]orchard join[/][dim] on {'it' if others == 1 else 'each one'}[/]"
    )
    try:
        with console.status(waiting, spinner="dots"):
            orchard.init(cluster=name, world_size=args.n, transport=transport, timeout=None)
        console.print(f"  [{PALETTE['ok']}]✓[/] all {args.n} Macs connected")
        _print_data_plane()

        _train(
            worker_fn, args, orchard._coordinator.snapshot,
            cluster=name, uid=uid, rank=0, role="coordinator", data_plane=_data_plane_label(),
        )
    finally:
        if zc:
            zc.unregister_all_services()
            zc.close()


def _open_browser(transport: str):
    if transport == "p2p":
        from .transport.p2p import P2PLiveBrowser
        return P2PLiveBrowser()
    from .cluster import LiveBrowser
    return LiveBrowser()


def _wait_for_cluster(browser, name: str, timeout: float) -> dict | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        match = next((c for c in browser.get_clusters() if c.get("name") == name), None)
        if match is not None:
            return match
        time.sleep(0.25)
    return None


def _choose_cluster(args, transport: str) -> dict | None:
    with console.status("[dim]starting discovery...[/]", spinner="dots"):
        browser = _open_browser(transport)
    try:
        if args.cluster_name:
            with console.status(f"looking for [bold]{args.cluster_name}[/]...", spinner="dots"):
                cluster = _wait_for_cluster(browser, args.cluster_name, timeout=15.0)
            if cluster is None:
                console.print(f"  [{PALETTE['bad']}]cluster '{args.cluster_name}' not found nearby[/]")
                sys.exit(1)
            return cluster

        from .ui.join import JoinApp
        app = JoinApp(browser, transport)
        app.run()
        return app.selected_cluster
    finally:
        browser.close()


def _save_script(name: str, content: str) -> str:
    path = os.path.join(tempfile.mkdtemp(prefix="orchard_"), os.path.basename(name))
    with open(path, "w") as f:
        f.write(content)
    return path


def cmd_join(args):
    import orchard

    _quiet_unless_logs(args)
    _register_cleanup()
    transport = _transport_name()

    cluster = _choose_cluster(args, transport)
    if cluster is None:
        return

    cluster_name = cluster["name"]
    cluster_uid = cluster.get("uid", "")
    expected = int(cluster.get("expected", 2))
    console.print(header_line(f"{cluster_name}  [{PALETTE['id']}]{cluster_uid}[/]", dim_extra="joining"))
    console.print()

    logging.disable(logging.CRITICAL)
    with console.status(f"connecting to [bold]{cluster_name}[/]...", spinner="dots"):
        orchard.init(cluster=cluster_name, world_size=expected, transport=transport, timeout=None)
    console.print(f"  [{PALETTE['ok']}]✓[/] connected as rank [bold]{orchard.rank}[/] of {expected}")
    _print_data_plane()

    if orchard._received_script is None:
        console.print(f"  [{PALETTE['bad']}]script not received from coordinator[/]")
        sys.exit(1)

    script_name, script_content = orchard._received_script
    console.print(f"  [dim]received {script_name} ({len(script_content):,} bytes)[/]")
    worker_fn = _load_main(_save_script(script_name, script_content))

    _train(
        worker_fn, args, orchard._worker_client.get_cluster_stats,
        cluster=cluster_name, uid=cluster_uid, rank=orchard.rank, role="worker",
        data_plane=_data_plane_label(),
    )


def cmd_status(_args):
    from rich.table import Table
    from rich.text import Text
    import orchard

    console = Console()
    print_banner(console, orchard.__version__)

    sysinfo = Table.grid(padding=(0, 2))
    sysinfo.add_column(justify="right", style=PALETTE["muted"], min_width=10)
    sysinfo.add_column()
    for k, v in _get_system_info().items():
        sysinfo.add_row(k, str(v))
    try:
        import mlx.core as mx
        sysinfo.add_row("mlx", mx.__version__)
    except ImportError:
        sysinfo.add_row("mlx", Text("not installed", style=PALETTE["bad"]))
    sysinfo.add_row("transport", _transport_name())

    console.print(Text("  system", style=PALETTE["accent"]))
    console.print(sysinfo)
    console.print()

    try:
        with console.status("[dim]scanning for clusters...[/]", spinner="dots"):
            browser = _open_browser(_transport_name())
            time.sleep(3.0)
            clusters = browser.get_clusters()
            browser.close()
    except Exception as e:
        console.print(Text(f"  cluster scan failed: {e}", style=PALETTE["bad"]))
        console.print()
        return

    if not clusters:
        console.print(Text("  no clusters nearby", style=PALETTE["muted"]))
        console.print()
        return

    table = Table(
        show_header=True, box=None, padding=(0, 2),
        title=Text("  clusters nearby", style=PALETTE["accent"]), title_justify="left",
    )
    table.add_column("name", style="bold")
    table.add_column("id", style=PALETTE["id"])
    table.add_column("script")
    table.add_column("size", style=PALETTE["ok"])
    table.add_column("host", style="dim")
    for c in clusters:
        table.add_row(
            c.get("name", "?"), c.get("uid", "?"), c.get("script", "?"),
            f"{c.get('expected', '?')} Macs", c.get("hostname", "?"),
        )
    console.print(table)
    console.print()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orchard", description="orchard — distributed ML for Apple Silicon")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run a training script on this Mac only")
    run_p.add_argument("script", help="Python file that defines main()")
    run_p.add_argument("--logs", action="store_true", help="print plain output instead of the dashboard")

    start_p = sub.add_parser("start", help="Start a training cluster")
    start_p.add_argument("script", help="Python file that defines main()")
    start_p.add_argument("-n", type=int, default=2, help="total number of Macs, including this one (default: 2)")
    start_p.add_argument("--name", default=None, help="cluster name (default: random)")
    start_p.add_argument("--logs", action="store_true", help="print plain output instead of the dashboard")

    join_p = sub.add_parser("join", help="Join a nearby training cluster")
    join_p.add_argument("cluster_name", nargs="?", default=None, help="join this cluster without the picker")
    join_p.add_argument("--logs", action="store_true", help="print plain output instead of the dashboard")

    sub.add_parser("status", help="Show system info and nearby clusters")
    return parser


def main():
    parser = _build_parser()
    args = parser.parse_args()
    commands = {"run": cmd_run, "start": cmd_start, "join": cmd_join, "status": cmd_status}
    command = commands.get(args.command)
    if command is None:
        import orchard
        print_banner(Console(), orchard.__version__)
        parser.print_help()
        return
    try:
        command(args)
    except KeyboardInterrupt:
        console.print("\n  [dim]cancelled[/]")
        sys.exit(130)
    except (TimeoutError, ConnectionError) as e:
        console.print(f"\n  [{PALETTE['bad']}]{e}[/]")
        sys.exit(1)


if __name__ == "__main__":
    main()
